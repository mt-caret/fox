open! Core
open! Ox_kernel
module X = Openxla.Op
module Shape = Openxla.Shape
module Capability = Openxla.Client.Cuda_capability

let tile_rows = 128
let tile_outputs = 128
let tile_inputs = 32

(* Restrict the specialization to measured shapes and hardware. This also guarantees
   complete tiles along the input and output axes, and signed 32-bit address offsets. *)
let supports ~(capability : Capability.t option) ~groups ~rows ~inputs ~outputs =
  match capability, groups, rows, inputs, outputs with
  | Some { major = 8; minor = 9 }, 8, 16_384, 512, (256 | 512 | 1024)
  | Some { major = 8; minor = 9 }, 8, 16_384, (256 | 1024), 512 -> true
  | _ -> false
;;

(* The ragged-dot contract partitions rows by the histogram of clamped IDs. Prefix
   endpoints come from that histogram even when the IDs are malformed. *)
let endpoints builder ~groups ~ids ~rows =
  let sizes = Grouped_outer.sizes builder ~groups ~ids ~rows in
  let dims = [: groups; groups :] in
  let axis i = X.iota builder ~axis:i (Shape.create_iarray S32 dims) in
  let mask = X.ge (axis 0) (axis 1) in
  let on_true = X.broadcast_in_dim_iarray sizes ~dims ~axes:[: 1 :] in
  let on_false = X.broadcast_in_dim_iarray (X.scalar_s64 builder #0L) ~dims ~axes:[::] in
  X.reduce_sum_iarray (X.select ~mask ~on_true ~on_false) ~axes:[: 1 :]
  |> fun x -> X.convert x S32
;;

let source ~name ~groups ~inputs ~outputs =
  let replace ~pattern n source =
    String.substr_replace_all source ~pattern ~with_:(Int.to_string n)
  in
  Grouped_linear_source.template
  |> String.substr_replace_all ~pattern:"@grouped_linear" ~with_:("@" ^ name)
  |> replace ~pattern:"$G" groups
  |> replace ~pattern:"$TM" tile_rows
  |> replace ~pattern:"$TN" tile_outputs
  |> replace ~pattern:"$TK" tile_inputs
  |> replace ~pattern:"$K" inputs
  |> replace ~pattern:"$N" outputs
;;

let lower ~builder ~capability ~groups ~ids ~lhs ~rhs ~mode ~fallback =
  let shape op =
    let shape = X.shape op in
    ~kind:(Shape.element_type shape), ~dims:(Shape.dims_iarray shape)
  in
  match shape ids, shape lhs, shape rhs with
  | ( (~kind:S64, ~dims:[: rows :])
    , (~kind:BF16, ~dims:[: l; inputs :])
    , (~kind:BF16, ~dims:[: e; r; c :]) )
    when e = groups && l = rows ->
    let ~inner, ~outputs =
      match mode with
      | `Matmul -> ~inner:r, ~outputs:c
      | `Matmul_transposed -> ~inner:c, ~outputs:r
    in
    if inputs <> inner || not (supports ~capability ~groups ~rows ~inputs ~outputs)
    then fallback ()
    else (
      let weight =
        match mode with
        | `Matmul -> rhs
        | `Matmul_transposed -> X.transpose_iarray rhs [: 0; 2; 1 :]
      in
      let name = sprintf "grouped_linear_%d_%d_%d" groups inputs outputs in
      (* At most one extra tile per boundary. Every program computes its group, masks the
         last partial tile and skips any unused tiles. *)
      let tiles = ((rows + tile_rows - 1) / tile_rows) + groups - 1 in
      X.unsafe_triton_call
        ~name
        ~ir:(source ~name ~groups ~inputs ~outputs)
        ~grid:(~x:(outputs / tile_outputs), ~y:tiles, ~z:1)
        ~num_warps:4
        ~num_stages:3
        ~results:[: Shape.create_iarray BF16 [: rows; outputs :] :]
        [: lhs; weight; endpoints builder ~groups ~ids ~rows :]
      |> fun outputs -> outputs.:(0))
  | _ -> fallback ()
;;

let%expect_test "specialize measured products in both directions" =
  let ada : Capability.t option = Some { major = 8; minor = 9 } in
  let show ?(capability = ada) ?(groups = 8) ?(rows = 16_384) ~inputs ~outputs () =
    print_s [%sexp (supports ~capability ~groups ~rows ~inputs ~outputs : bool)]
  in
  show ~inputs:512 ~outputs:256 ();
  [%expect {| true |}];
  show ~inputs:256 ~outputs:512 ();
  [%expect {| true |}];
  show ~inputs:512 ~outputs:1024 ();
  [%expect {| true |}];
  show ~inputs:512 ~outputs:513 ();
  [%expect {| false |}];
  show ~rows:16_385 ~inputs:512 ~outputs:512 ();
  [%expect {| false |}];
  show ~groups:64 ~inputs:512 ~outputs:512 ();
  [%expect {| false |}];
  show ~capability:(Some { major = 10; minor = 3 }) ~inputs:512 ~outputs:512 ();
  [%expect {| false |}];
  show ~capability:None ~inputs:512 ~outputs:512 ();
  [%expect {| false |}]
;;
