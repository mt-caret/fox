open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module C = Openxla.Computation
module Builder = Openxla.Builder

let prepend n (shape : Shape.t) = { shape with dims = Iarray.append [: n :] shape.dims }

let empty builder (shape : Shape.t) =
  let zero =
    match shape.type_ with
    | T Bool -> X.scalar_pred builder false
    | T Int64 -> X.scalar_s64 builder #0L
    | T Bfloat16 -> X.convert (X.scalar_f32 builder #0.s) BF16
    | T Float32 -> X.scalar_f32 builder #0.s
    | T Float -> X.scalar_f64 builder #0.
  in
  X.broadcast_in_dim_iarray zero ~dims:shape.dims ~axes:[::]
;;

let lower
  ?arguments
  ?(reverse = false)
  main
  ~parameter
  ~steps
  ~carry
  ~items
  ~outputs
  ~captures
  ~step
  =
  let params ?(start = 0) builder shapes =
    List.mapi shapes ~f:(fun i shape -> parameter builder ~index:(start + i) shape)
  in
  let outer ?(start = 0) shapes =
    match arguments with
    | None -> params main ~start shapes
    | Some args -> List.sub args ~pos:start ~len:(List.length shapes)
  in
  let carry_count = List.length carry in
  let input_shapes = List.map items ~f:(prepend steps) in
  let output_shapes = List.map outputs ~f:(prepend steps) in
  let initial = outer carry in
  let inputs = outer input_shapes ~start:carry_count in
  let stacks = List.map output_shapes ~f:(empty main) in
  if steps = 0
  then initial @ stacks, None
  else (
    (* The changing fields come first, so the final state and outputs form one contiguous
       range. Sequences and captures pass through unchanged. *)
    let index : Shape.t = { dims = [::]; type_ = T Int64 } in
    let constants = outer captures ~start:(carry_count + List.length items) in
    let shapes = [ index ] @ carry @ output_shapes @ input_shapes @ captures in
    let flag_index = List.length shapes in
    let body = Builder.create "scan_body" in
    let i, fields =
      match params body shapes with
      | i :: fields -> i, fields
      | [] -> assert false
    in
    let #(state, fields) = List.split_n fields carry_count in
    let #(buffers, fields) = List.split_n fields (List.length outputs) in
    let #(sequences, captured) = List.split_n fields (List.length items) in
    let position =
      if reverse then X.sub (X.scalar_s64 body (I64.of_int (steps - 1))) i else i
    in
    let indices = X.reshape_iarray position [: 1 :] in
    let slice sequence item =
      X.index_select sequence ~axis:0 ~indices
      |> fun v -> X.reshape_iarray v (Shape.dims item)
    in
    let arguments = state @ List.map2_exn sequences items ~f:slice in
    let results, check = step body ~arguments ~captures:captured in
    let #(next, ys) = List.split_n results carry_count in
    let zero = X.scalar_s64 body #0L in
    let write buffer y shape =
      let dims = (prepend 1 shape).dims in
      let update = X.reshape_iarray y dims in
      let starts =
        Iarray.Local.init (Iarray.length dims) ~f:(fun axis ->
          if axis = 0 then position else zero)
      in
      X.dynamic_update_slice buffer ~update ~starts [@nontail]
    in
    let written = List.map3_exn buffers ys outputs ~f:write in
    let flag (check : Device_check.t) = Device_check.shape check.kind in
    let with_flag fields ~f =
      match check with
      | None -> fields
      | Some check -> fields @ [ f check ]
    in
    let body =
      with_flag
        ([ X.add i (X.scalar_s64 body #1L) ] @ next @ written @ sequences @ captured)
        ~f:(fun check ->
          let valid = parameter body ~index:flag_index (flag check) in
          X.bit_and valid check.valid)
      |> Iarray.of_list
      |> C.tuple_iarray
    in
    let init =
      with_flag
        ([ X.scalar_s64 main #0L ] @ initial @ stacks @ inputs @ constants)
        ~f:(fun check -> Device_check.align main check.kind None)
      |> Iarray.of_list
    in
    let cond = Builder.create "scan_condition" in
    let i = List.hd_exn (params cond (with_flag shapes ~f:flag)) in
    let condition = C.build (X.lt i (X.scalar_s64 cond (I64.of_int steps))) in
    let result = C.while_loop ~init ~condition ~body in
    let values =
      Iarray.sub result ~pos:1 ~len:(carry_count + List.length outputs) |> Iarray.to_list
    in
    values, Option.map check ~f:(fun check -> { check with valid = result.:(flag_index) }))
;;
