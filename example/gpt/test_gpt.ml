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

let%expect_test "mixed projection products and parameter gradients" =
  let ids = Value.indices (Iarray.init Model.context ~f:(fun _ -> 0)) in
  let ids = eval ~f:(fun () -> Value.reshape ids ~dims:[: 1; Model.context :]) in
  let in_tree_def =
    Model.create ~vocabulary:2 ~seed:42 |> Model.tree_of_t |> Value_tree.to_def
  in
  let products ~bf16 =
    let%fox f (weights : Model.t) : (Value.t[@shape []]) =
      (Model.forward ~bf16 () [@fox]) weights ids |> Value.sum
    in
    let expr =
      build_expr (module Model) (module Model) ~in_tree_def ~f:(fun weights ->
        (Fox.grad f [@fox]) weights)
    in
    let counts values =
      List.sort_and_group values ~compare:Sexp.compare
      |> List.map ~f:(fun group ->
        [%sexp (List.hd_exn group : Sexp.t), (List.length group : int)])
    in
    let dtype x = (Expr.Atom.shape x).type_ in
    let gradients =
      List.map (Nonempty_list.to_list expr.return_vals) ~f:(fun x ->
        [%sexp (dtype x : Type.Packed.t)])
      |> counts
    in
    let products =
      List.filter_map expr.equations ~f:(fun eq ->
        match eq.op with
        | Matmul { lhs; rhs; precision = _; out_type = _ } ->
          Some
            [%sexp
              ((dtype lhs, dtype rhs, eq.var.shape.type_)
               : Type.Packed.t * Type.Packed.t * Type.Packed.t)]
        | _ -> None)
      |> counts
    in
    print_s [%message (bf16 : bool) (products : Sexp.t list) (gradients : Sexp.t list)]
  in
  (* Count products by (left input, right input, result). Each of six blocks has four
     projections, each with two adjoints. *)
  products ~bf16:false;
  products ~bf16:true;
  [%expect
    {|
    ((bf16 false) (products (((Float32 Float32 Float32) 111)))
     (gradients ((Float32 26))))
    ((bf16 true)
     (products
      (((Bfloat16 Bfloat16 Bfloat16) 72) ((Float32 Float32 Float32) 39)))
     (gradients ((Float32 26))))
    |}]
;;
