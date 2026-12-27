open! Core
open! Fox_core

let%expect_test "validation windows and targets stay on the held-out side of the split" =
  let corpus =
    Corpus.of_string
      (String.init 1000 ~f:(fun i -> if i = 0 || i >= 900 then 'z' else 'a'))
  in
  let unique_tokens tensor =
    let ids = ref Int64.Set.empty in
    Tensor.Typed.iter (Value.to_typed_tensor_exn Int64 tensor) ~f:(fun id ->
      ids := Set.add !ids id);
    !ids
  in
  let windows = Corpus.train corpus ~seed:42 ~step:1 in
  let ~ids:_, ~targets = eval ~f:(fun () -> (Gpt_inputs.tokens [@fox]) windows) in
  let training_targets = unique_tokens targets in
  let validation =
    List.init 8 ~f:(fun batch_index ->
      Corpus.validation corpus ~batch_index |> unique_tokens)
  in
  print_s [%message (training_targets : Int64.Set.t) (validation : Int64.Set.t list)];
  [%expect {| ((training_targets (0)) (validation ((1) (1) (1) (1) (1) (1) (1) (1)))) |}]
;;

let%expect_test "generation uses the last real token in both short and sliding contexts" =
  let corpus = Corpus.of_string (String.concat (List.init 500 ~f:(fun _ -> "ab"))) in
  let show prompt =
    let text = Buffer.create (String.length prompt) in
    Buffer.add_string text prompt;
    let ~ids, ~position = Corpus.generation_input corpus text in
    let index = Tensor.Typed.get (Value.to_typed_tensor_exn Int64 position) [::] in
    let index = Int64.to_int_exn index in
    let ids = Value.to_typed_tensor_exn Int64 ids in
    let last_token = Tensor.Typed.get ids [: 0; index :] in
    print_s [%message (index : int) (last_token : int64)]
  in
  show "ab";
  [%expect {| ((index 1) (last_token 1)) |}];
  show (String.make Model.context 'a' ^ "b");
  [%expect {| ((index 63) (last_token 1)) |}]
;;

let%expect_test "the final input token cannot affect earlier logits" =
  let forward = Fox.jit ~result:`Host (Model.forward ()) in
  let model = Model.create ~seed:42 ~vocabulary:2 in
  let ids =
    Iarray.init (2 * Model.context) ~f:(fun i ->
      if i = (2 * Model.context) - 1 then 1 else 0)
    |> Tensor.indices
    |> Tensor.reshape ~dims:[: 2; Model.context :]
    |> Value.of_tensor
  in
  let logits = forward model ids |> Value.to_typed_tensor_exn Float32 in
  let same position =
    List.for_all [ 0; 1 ] ~f:(fun token ->
      let at row = Tensor.Typed.get logits [: row; position; token :] in
      Float32.equal (at 0) (at 1))
  in
  let changed = List.filter (List.range 0 Model.context) ~f:(Fn.non same) in
  print_s [%message (changed : int list)];
  [%expect {| (changed (63)) |}]
;;
