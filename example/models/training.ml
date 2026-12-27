open! Core
open! Fox_core

type 'a t =
  { forward : params:Layers.params -> 'a -> Value.t
  ; train : int -> 'a * Value.t
  ; validation : 'a * Value.t
  ; steps : int
  ; learning_rate : float
  }

let labels ~classes ids =
  let dims = Iarray.append (Tensor.dims ids) [: classes :] in
  let targets = Tensor.Typed.create Float32 ~dims 0.0s in
  let count = ref 0 in
  Tensor.Typed.iteri (Tensor.to_typed_exn Int64 ids) ~f:(fun index id ->
    match Int64.to_int_exn id with
    | -1 -> ()
    | i when i >= 0 && i < classes ->
      Int.incr count;
      Tensor.Typed.set targets (Iarray.append index [: i :]) 1.0s
    | _ -> raise_s [%message "Invalid class ID" (id : int64) (classes : int)]);
  if !count = 0 then invalid_arg "A batch needs at least one unmasked label";
  Value.of_typed_tensor targets
;;

let%fox cross_entropy
  (logits : (Value.t[@shape prefix @ [ classes ]]))
  (targets : (Value.t[@shape prefix @ [ classes ]]))
  : (Value.t[@shape []])
  =
  let dims = `Just (Nonempty_list.singleton (-1)) in
  let expand = Value.broadcast ~dims:(Value.dims logits) in
  let open Value.O in
  let shifted = logits - expand (Value.max logits ~dims ~keep_dims:true) in
  let log_z = Value.log (Value.sum (Value.exp shifted) ~dims ~keep_dims:true) in
  (* Masked rows have all-zero targets. Count only unmasked labels. *)
  Value.sum (targets * (expand log_z - shifted)) / Value.sum targets
;;

let accuracy logits ~targets =
  [%test_eq: Shape.t] (Value.shape logits) (Value.shape targets);
  let classes = Iarray.last_exn (Value.dims logits) in
  let accuracy (type a) (type_ : a Type.t) ~greater ~is_one =
    let rows t =
      Tensor.reshape (Value.to_tensor_exn t) ~dims:[: -1; classes :]
      |> Tensor.to_typed_exn type_
    in
    let logits = rows logits in
    let targets = rows targets in
    let correct = ref 0 in
    let total = ref 0 in
    for row = 0 to (Tensor.Typed.dims logits).:(0) - 1 do
      let score i = Tensor.Typed.get logits [: row; i :] in
      let prediction = ref 0 in
      let target = ref None in
      for i = 0 to classes - 1 do
        if greater (score i) (score !prediction) then prediction := i;
        if is_one (Tensor.Typed.get targets [: row; i :]) then target := Some i
      done;
      Option.iter !target ~f:(fun i ->
        Int.incr total;
        if i = !prediction then Int.incr correct)
    done;
    Float.of_int !correct /. Float.of_int !total
  in
  match Type.Packed.float_exn (Value.type_ logits) with
  | Float -> accuracy Float ~greater:Float.( > ) ~is_one:Float.(( = ) 1.)
  | Bfloat16 ->
    accuracy
      Bfloat16
      ~greater:(fun a b -> Float32.(Bfloat16.to_float32 a > Bfloat16.to_float32 b))
      ~is_one:(Bfloat16.equal (Bfloat16.of_float 1.))
  | Float32 -> accuracy Float32 ~greater:Float32.( > ) ~is_one:Float32.(( = ) 1.0s)
;;

let%expect_test "masked labels do not contribute a target" =
  labels ~classes:3 (Tensor.indices [: 1; -1; 0 :])
  |> Value.to_tensor_exn
  |> [%sexp_of: Tensor.t]
  |> print_s;
  [%expect {| ((0 1 0) (0 0 0) (1 0 0)) |}]
;;

let%test_unit "stable cross-entropy and accuracy ignore masked rows" =
  let targets = labels ~classes:2 (Tensor.indices [: 0; -1; 1 :]) in
  let logits =
    Tensor.of_list2_exn
      Float32
      [ [ 1000.0s; 1000.0s ]; [ 1000.0s; -1000.0s ]; [ -1000.0s; -1000.0s ] ]
    |> Value.of_tensor
  in
  let ~value:loss, ~gradient =
    eval ~f:(fun () ->
      grad_and_value' ~f:(fun x -> (cross_entropy [@fox]) x targets) ~x:logits)
  in
  assert (Float.(abs (Value.to_float_exn loss - log 2.) < 1e-6));
  [%test_eq: float] (accuracy logits ~targets) 0.5;
  let expected =
    Tensor.of_list2_exn Float32 [ [ -0.25s; 0.25s ]; [ 0.0s; 0.0s ]; [ 0.25s; -0.25s ] ]
  in
  assert (Tensor.allclose expected (Value.to_tensor_exn gradient))
;;

let%test_unit "invalid batches cannot silently produce a zero denominator" =
  List.iter [ [: -1 :]; [: -2 :]; [: 2 :]; [::] ] ~f:(fun ids ->
    assert (Exn.does_raise (fun () -> labels ~classes:2 (Tensor.indices ids))))
;;

let%test_unit "cross entropy keeps batch and sequence axes distinct" =
  let logits = Layers.weight ~seed:1 [: 2; 3; 4 :] in
  let targets = Layers.weight ~seed:2 [: 6; 4 :] in
  match
    Or_error.try_with (fun () ->
      eval ~f:(fun () -> (cross_entropy [@fox]) logits targets))
  with
  | Ok _ -> failwith "accepted flattened targets"
  | Error e ->
    assert (
      String.is_substring (Error.to_string_hum e) ~substring:"Fox shape prefix mismatch")
;;
