open! Core
open! Ox_kernel
module X = Openxla.Op
module Shape = Openxla.Shape

(* For 64 experts the same histogram fits in every program. Partition the output into
   complete tiles, independently of the number of tokens routed to each expert. *)
let experts = 64
let tile_inputs = 128
let tile_outputs = 64
let tile_rows = 32

let supports ~groups ~rows ~inputs ~outputs =
  (* TTIR uses signed 32-bit offsets. Include the masked loads in the final tile. Dividing
     first avoids overflowing while checking the output size. *)
  let limit = 0x7fff_ffff in
  groups = experts
  && inputs > 0
  && inputs % tile_inputs = 0
  && outputs > 0
  && outputs % tile_outputs = 0
  && rows > 0
  && rows <= (limit / Int.max inputs outputs) - (tile_rows - 1)
  && inputs <= limit / groups / outputs
;;

let source ~name ~inputs ~outputs =
  let replace ~pattern n source =
    String.substr_replace_all source ~pattern ~with_:(Int.to_string n)
  in
  Grouped_outer_source.template
  |> String.substr_replace_all ~pattern:"@grouped_outer" ~with_:("@" ^ name)
  |> replace ~pattern:"$G" experts
  |> replace ~pattern:"$TM" tile_inputs
  |> replace ~pattern:"$TN" tile_outputs
  |> replace ~pattern:"$TK" tile_rows
  |> replace ~pattern:"$M" inputs
  |> replace ~pattern:"$N" outputs
;;

(* Match [Openxla.Op.Ragged_dot.of_ids] so XLA can share this histogram with the forward
   and input gradient products. No row reordering takes place here. *)
let sizes builder ~ids ~rows =
  let fill n x = X.broadcast_in_dim_iarray x ~dims:[: n :] ~axes:[::] in
  let zero = X.scalar_s64 builder #0L in
  let last = X.scalar_s64 builder (I64.of_int (experts - 1)) in
  let indices = X.min (X.max ids zero) last in
  X.index_add
    (fill experts zero)
    ~axis:0
    ~indices
    ~updates:(fill rows (X.scalar_s64 builder #1L))
;;

let lower ~builder ~groups ~ids ~lhs ~rhs ~fallback =
  let dims type_ op =
    let shape = X.shape op in
    if Openxla.Element_type.equal (Shape.element_type shape) type_
    then Some (Shape.dims_iarray shape)
    else None
  in
  match dims S64 ids, dims BF16 lhs, dims BF16 rhs with
  | Some [: rows :], Some [: l; inputs :], Some [: r; outputs :]
    when rows = l && rows = r && supports ~groups ~rows ~inputs ~outputs ->
    let name = sprintf "grouped_outer_%d_%d" inputs outputs in
    X.unsafe_triton_call
      ~name
      ~ir:(source ~name ~inputs ~outputs)
      ~grid:(~x:(outputs / tile_outputs), ~y:(inputs / tile_inputs), ~z:experts)
      ~num_warps:4
      ~num_stages:3
      ~results:[: Shape.create_iarray BF16 [: experts; inputs; outputs :] :]
      [: lhs; rhs; sizes builder ~ids ~rows :]
    |> fun outputs -> outputs.:(0)
  | _ -> fallback ()
;;

let%expect_test "a complete output tile and every masked load must fit" =
  let show ~rows ~inputs ~outputs =
    let tiled = supports ~groups:64 ~rows ~inputs ~outputs in
    print_s [%message (rows : int) (inputs : int) (outputs : int) (tiled : bool)]
  in
  (* 4,096 tokens, each routed to six experts. *)
  show ~rows:24_576 ~inputs:2048 ~outputs:2816;
  [%expect {| ((rows 24576) (inputs 2048) (outputs 2816) (tiled true)) |}];
  show ~rows:24_576 ~inputs:1408 ~outputs:2048;
  [%expect {| ((rows 24576) (inputs 1408) (outputs 2048) (tiled true)) |}];
  (* Either incomplete output axis would require a masked store. *)
  show ~rows:32 ~inputs:192 ~outputs:64;
  [%expect {| ((rows 32) (inputs 192) (outputs 64) (tiled false)) |}];
  show ~rows:32 ~inputs:128 ~outputs:96;
  [%expect {| ((rows 32) (inputs 128) (outputs 96) (tiled false)) |}];
  (* The output is too large even though the two inputs fit. *)
  show ~rows:32 ~inputs:8320 ~outputs:4096;
  [%expect {| ((rows 32) (inputs 8320) (outputs 4096) (tiled false)) |}];
  (* The final row fits, but a masked load after it could overflow. *)
  show ~rows:524_287 ~inputs:4096 ~outputs:64;
  [%expect {| ((rows 524287) (inputs 4096) (outputs 64) (tiled false)) |}]
;;
