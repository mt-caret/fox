open! Core
open! Ox
open! Fox_core

(* Hash multipliers from modded-nanoGPT. Use the actual previous token for the first
   bigram. Keep all history inside the current input window.
   https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/ngram_table.py#L95-L118 *)
let sign_count = 8192

module Hashes = struct
  type t = { packed : Value.t [@shape [ batch; time; 2; 2 ]] } [@@deriving fox]

  (* Multiplication and xor are int32 operations in the reference. The low bits of the xor
     do not depend on the high bits of any input, so truncate once, before mod. *)
  let row x ~reserved = Int32.to_int_exn (Int32.of_int_trunc x) % reserved
  let sign x = x land (sign_count - 1)

  let create ~rows_per_channel windows =
    let reserved = rows_per_channel - 1 in
    if reserved < 1 then invalid_arg "Ngram: need at least two rows per channel";
    let ~rows, ~time =
      match Value.dims windows with
      | [: rows; window :] when window > 1 -> ~rows, ~time:(window - 1)
      | _ -> invalid_arg "Ngram: expected token windows with at least two columns"
    in
    if time > Int.max_value / 4 / Int.max 1 rows
    then invalid_arg "Ngram: sequence too long to pack row and sign indices";
    let windows = Value.to_typed_tensor_exn Int64 windows in
    let packed =
      Tensor.Typed.I64.init_rows ~rows ~columns:(4 * time) ~f:(fun ~row:sequence ->
        let current = ref 0 in
        let previous = ref 0 in
        let earlier = ref 0 in
        fun ~column ->
          let position = column lsr 2 in
          let bigram ~a ~b = !current * a lxor (!previous * b) in
          let trigram ~a ~b ~c = bigram ~a ~b lxor (!earlier * c) in
          let id =
            match column land 3 with
            | 0 ->
              earlier := !previous;
              previous := !current;
              current
              := Tensor.Typed.I64.get windows [: sequence; position :] |> I64.to_int_trunc;
              if position = 0
              then reserved
              else row (bigram ~a:36_313 ~b:27_191) ~reserved
            | 1 ->
              let slot =
                if position < 2
                then reserved
                else row (trigram ~a:17_351 ~b:60_961 ~c:45_259) ~reserved
              in
              rows_per_channel + slot
            | 2 -> if position = 0 then 0 else sign (bigram ~a:48_271 ~b:30_011)
            | _ ->
              if position < 2 then 0 else sign (trigram ~a:58_699 ~b:39_779 ~c:26_801)
          in
          I64.of_int id)
      |> Tensor.of_typed
      |> Tensor.reshape ~dims:[: rows; time; 2; 2 :]
      |> Value.of_tensor
    in
    { packed }
  ;;
end

let%expect_test "signed n-grams use a local prefix, never the final target or another row"
  =
  let show rows =
    let windows = Value.of_tensor (Tensor.of_list2_exn Int64 rows) in
    let { Hashes.packed } = Hashes.create ~rows_per_channel:19 windows in
    let hashes = Value.to_typed_tensor_exn Int64 packed in
    let hashes =
      List.init (List.length rows) ~f:(fun i ->
        List.init 3 ~f:(fun j ->
          let read ~kind ~order =
            Tensor.Typed.I64.get hashes [: i; j; kind; order :] |> I64.to_int_trunc
          in
          [ read ~kind:0 ~order:0
          ; read ~kind:0 ~order:1
          ; read ~kind:1 ~order:0
          ; read ~kind:1 ~order:1
          ]))
    in
    print_s [%sexp (hashes : int list list list)]
  in
  show [ [ 1L; 2L; 3L; 4L ]; [ 1L; 2L; 3L; 5L ] ];
  [%expect
    {|
    (((18 37 0 0) (7 37 3109 0) (7 23 8155 4502))
     ((18 37 0 0) (7 37 3109 0) (7 23 8155 4502)))
    |}];
  show [ [ 7L; 2L; 3L; 4L ]; [ 1L; 2L; 3L; 5L ] ];
  [%expect
    {|
    (((18 37 0 0) (9 37 3459 0) (7 21 8155 1520))
     ((18 37 0 0) (7 37 3109 0) (7 23 8155 4502)))
    |}];
  show [ [ 40L; 49_999L; 45_671L; 0L ] ];
  [%expect {| (((18 37 0 0) (17 37 3097 0) (6 27 5564 8))) |}]
;;

module Config = struct
  type t =
    { rows_per_channel : int
    ; channels : int
    ; peak : float
    ; signs : (Value.t[@sexp.opaque])
    }
  [@@deriving sexp_of]

  let create ~rows_per_channel ~channels ~peak ~seed =
    let peak = Float32.to_float (Float32.of_float peak) in
    if rows_per_channel < 2
       || channels <= 0
       || not (Float.is_finite peak && Float.(peak > 0.))
    then invalid_arg "Ngram: expected positive dimensions and learning rate";
    (* Each replica stores and updates the entire table. Limit the Float32 weights to 64
       MiB. *)
    if rows_per_channel > 8_388_608 / channels
    then invalid_arg "Ngram: the dense table would exceed 16,777,216 parameters";
    if channels > 16_777_216 / sign_count
    then invalid_arg "Ngram: the sign pool would exceed 64 MiB";
    let signs =
      Fox_random.fold_in (Fox_random.key seed) 4
      |> Fox_random.normal ~type_:Float32 ~dims:[: sign_count; channels :]
      |> Value.to_typed_tensor_exn Float32
      |> Tensor.Typed.F32.map ~f:(fun x ->
        if F32.O.(x < #0.s) then F32.unbox (-1.s) else #1.s)
      |> Value.of_typed_tensor
    in
    { rows_per_channel; channels; peak; signs }
  ;;
end

module Batch = struct
  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; hashes :
        (Hashes.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Hashes))])
    }
  [@@deriving fox]

  let create ~config windows =
    let hashes =
      Option.map config ~f:(fun (config : Config.t) ->
        Hashes.create ~rows_per_channel:config.rows_per_channel windows)
    in
    { windows; hashes }
  ;;

  (* Add the scan axis to every leaf after reading all the windows for one update. *)
  let stack t ~count =
    if count <= 0 || (Value.dims t.windows).:(0) % count <> 0
    then invalid_arg "Ngram: expected equally sized microbatches";
    tree_of_t t
    |> Value_tree.map ~f:(fun x ->
      let dims = Value.dims x in
      let dims = Iarray.append [: count :] (Iarray.set dims 0 (dims.:(0) / count)) in
      Value.to_tensor_exn x |> Tensor.reshape ~dims |> Value.of_tensor)
    |> t_of_tree
  ;;
end

module Table = struct
  type t = { weights : Value.t [@shape [ rows; channels ]] } [@@deriving fox]

  let create (config : Config.t) =
    let dims = [: 2 * config.rows_per_channel; config.channels :] in
    { weights = Tensor.Typed.F32.create ~dims #0.s |> Value.of_typed_tensor }
  ;;
end

module Moment = struct
  type t = { squares : Value.t [@shape [ rows; 1 ]] } [@@deriving fox]

  let%fox zeros ({ weights } : Table.t) : t =
    let rows = (Value.dims weights).:(0) in
    { squares = Value.broadcast (Value.scalar_like weights 0.) ~dims:[: rows; 1 :] }
  ;;
end

let%fox read
  ~(signs : (Value.t[@shape [ pool; channels ]]))
  ~(weights : (Value.t[@shape [ rows; channels ]]))
  ({ packed } : Hashes.t)
  : (Value.t[@shape [ batch; time; channels ]])
  =
  let dims = Value.dims packed in
  let indices i =
    Value.slice packed ~dim:2 ~start:i ~stop:(i + 1)
    |> Value.reshape ~dims:[: dims.:(0); dims.:(1); 2 :]
  in
  let entries = (Fox_nn.embedding [@fox]) ~weight:weights (indices 0) in
  let signs = (Fox_nn.embedding [@fox]) ~weight:signs (indices 1) in
  Value.mul entries signs |> Value.sum ~dims:(`Just [ 2 ])
;;

(* No momentum. Rows without a gradient keep their weights and decay their scalar second
   moment. Weight decay acts only where it agrees with the descent direction. *)
let%fox update
  ~(peak : (float[@static]))
  ~(rate : (Value.t[@shape []]))
  ~(correction : (Value.t[@shape []]))
  ~(gradients : Table.t)
  ({ weights } : Table.t)
  ({ squares } : Moment.t)
  : table:Table.t * moment:Moment.t
  =
  let gradients = gradients.weights in
  let expand ~like x = Value.broadcast x ~dims:(Value.dims like) in
  let mean =
    Value.mul gradients gradients |> Value.mean ~dims:(`Just [ 1 ]) ~keep_dims:true
  in
  let squares = Value.add (Value.scale squares 0.95) (Value.scale mean 0.05) in
  let denom =
    Value.mul squares (expand ~like:squares correction)
    |> Value.sqrt
    |> Value.add (expand ~like:squares (Value.scalar_like squares 1e-10))
    |> expand ~like:weights
  in
  let zero = expand ~like:weights (Value.scalar_like weights 0.) in
  let decay =
    Value.select
      ~mask:(Value.gt (Value.mul gradients weights) zero)
      ~on_true:weights
      ~on_false:zero
    |> fun x -> Value.scale x 0.025
  in
  let direction = Value.add (Value.div gradients denom) decay in
  let weights =
    Value.sub weights (Value.mul direction (expand ~like:weights (Value.scale rate peak)))
  in
  ~table:{ weights }, ~moment:{ squares }
;;

let%expect_test "two colliding keys read opposite signs and sum the signed gradients" =
  let packed =
    Tensor.indices [: 0; 1; 0; 1; 0; 1; 1; 0 :]
    |> Tensor.reshape ~dims:[: 1; 2; 2; 2 :]
    |> Value.of_tensor
  in
  let hashes = { Hashes.packed } in
  let matrix data = Value.of_tensor (Tensor.of_list2_exn Float32 data) in
  let signs = matrix [ [ 1.s; 1.s ]; [ -1.s; 1.s ] ] in
  let weights = matrix [ [ 5.s; 7.s ]; [ 3.s; -1.s ]; [ 0.s; 1.s ] ] in
  let run = Fox.jit ~result:`Host read in
  let output = run ~signs ~weights hashes in
  print_s [%message (output : Value.t)];
  [%expect {| (output (Tensor (((2 6) (-2 6))) (dims (1 2 2)) (type_ Float32))) |}];
  let%fox loss (weights : (Value.t[@shape [ rows; channels ]])) : (Value.t[@shape []]) =
    (read [@fox]) ~signs ~weights hashes |> Value.sum
  in
  let gradient = Fox.jit ~result:`Host (Fox.grad loss) weights in
  print_s [%message (gradient : Value.t)];
  [%expect {| (gradient (Tensor ((0 2) (0 2) (0 0)) (dims (3 2)) (type_ Float32))) |}]
;;

let%expect_test "row RMS shares one scale and only updates rows with a gradient" =
  let matrix data = Value.of_tensor (Tensor.of_list2_exn Float32 data) in
  let table : Table.t = { weights = matrix [ [ 2.s; 2.s ]; [ 3.s; 4.s ] ] } in
  let gradients : Table.t = { weights = matrix [ [ 2.s; -2.s ]; [ 0.s; 0.s ] ] } in
  let moment : Moment.t = { squares = matrix [ [ 0.s ]; [ 4.s ] ] } in
  let run = Fox.jit ~result:`Host (update ~peak:0.2) in
  let ~table:{ weights }, ~moment:{ squares } =
    run
      ~rate:(Value.of_float32 1.s)
      ~correction:(Value.of_float32 20.s)
      ~gradients
      table
      moment
  in
  print_s [%message (weights : Value.t) (squares : Value.t)];
  [%expect
    {|
    ((weights
      (Tensor ((1.78999996 2.20000005) (3 4)) (dims (2 2)) (type_ Float32)))
     (squares (Tensor ((0.200000003) (3.79999995)) (dims (2 1)) (type_ Float32))))
    |}]
;;
