open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core

let json =
  Yojson.Raw.from_string
    {|{"model_type":"llama","hidden_act":"silu","attention_bias":false,
          "mlp_bias":false,"tie_word_embeddings":false,"hidden_size":8,
          "num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,
          "intermediate_size":9,"vocab_size":7,"rms_norm_eps":1e-6,
          "max_position_embeddings":5,"rope_theta":10000}|}
;;

let config = Config.parse json

let with_setting name setting =
  let fields = Yojson.Raw.Util.to_assoc json in
  `Assoc ((name, setting) :: List.Assoc.remove fields name ~equal:String.equal)
;;

let change name setting =
  require_does_raise (fun () -> Config.parse (with_setting name setting))
;;

let%expect_test "reject incompatible head geometry and alternate model behavior" =
  change "num_key_value_heads" (`Intlit "3");
  [%expect
    {|
    ("Incompatible head counts"
      (width    8)
      (heads    4)
      (kv_heads 3))
    |}];
  change "rope_scaling" (`Assoc [ "factor", `Intlit "2" ]);
  [%expect
    {|
    ("Unsupported Llama setting"
      (name     rope_scaling)
      (expected null)
      (actual   "{\"factor\":2}"))
    |}];
  change "partial_rotary_factor" (`Floatlit "0.5");
  [%expect {| (Invalid_argument "Expected full-depth rotary embeddings") |}];
  change "attention_bias" (`Bool true);
  [%expect
    {|
    ("Unsupported Llama setting"
      (name     attention_bias)
      (expected false)
      (actual   true))
    |}]
;;

let%expect_test "reject overflowing dimensions and invalid Float32 constants" =
  change "num_hidden_layers" (Yojson.Raw.from_string "46116860184273879041");
  [%expect
    {|
    ("Expected a positive dimension representable as an int"
     (name  num_hidden_layers)
     (value 46116860184273879041))
    |}];
  change "rms_norm_eps" (`Floatlit "1e-60");
  [%expect {| (Invalid_argument "Expected finite positive Float32 rms_norm_eps") |}];
  change "rope_theta" (`Intlit "0");
  [%expect {| (Invalid_argument "Expected finite positive Float32 rope_theta") |}];
  change "rope_theta" (`Floatlit "NaN");
  [%expect {| (Invalid_argument "Expected finite positive Float32 rope_theta") |}];
  change
    "rope_parameters"
    (Yojson.Raw.from_string {|{"rope_type":"default","rope_theta":1e60}|});
  [%expect {| (Invalid_argument "Expected finite positive Float32 rope_theta") |}]
;;

let tensors =
  let d = config.width in
  let h = config.intermediate in
  let kv = config.kv_heads * config.depth in
  let embedding = [: config.vocabulary; d :] in
  [ "model.embed_tokens.weight", embedding
  ; "model.layers.0.input_layernorm.weight", [: d :]
  ; "model.layers.0.post_attention_layernorm.weight", [: d :]
  ; "model.layers.0.self_attn.q_proj.weight", [: d; d :]
  ; "model.layers.0.self_attn.k_proj.weight", [: kv; d :]
  ; "model.layers.0.self_attn.v_proj.weight", [: kv; d :]
  ; "model.layers.0.self_attn.o_proj.weight", [: d; d :]
  ; "model.layers.0.mlp.gate_proj.weight", [: h; d :]
  ; "model.layers.0.mlp.up_proj.weight", [: h; d :]
  ; "model.layers.0.mlp.down_proj.weight", [: d; h :]
  ; "model.norm.weight", [: d :]
  ; "lm_head.weight", embedding
  ]
  |> List.mapi ~f:(fun i (name, dims) ->
    let tensor =
      Tensor.init Float32 ~dims ~f:(fun index ->
        let phase = Iarray.fold index ~init:(i + 1) ~f:(fun n x -> (11 * n) + x) in
        Float32.of_float (Float.sin (Float.of_int phase) *. 0.5))
    in
    name, tensor)
  |> String.Map.of_alist_exn
;;

let model = Model.of_tensors_exn config tensors

let%expect_test "every cached logit equals its full causal counterpart through capacity" =
  let ~full, ~cached = Decoder.compare_logits config model ~ids:[ 6; 4; 1; 4; 0 ] in
  let all_logits_match = Tensor.allclose full cached in
  let first tensor =
    Tensor.slice tensor ~dim:1 ~start:0 ~stop:1 |> Tensor.reshape ~dims:[: 7 :]
  in
  let rounded tensor =
    Tensor.to_typed_exn Float32 tensor
    |> Tensor.Typed.map Float ~f:(fun x ->
      Float.round_decimal ~decimal_digits:5 (Float32.to_float x))
    |> Tensor.of_typed
  in
  print_s
    [%message
      ""
        (all_logits_match : bool)
        ~shape:(Tensor.dims cached : int iarray)
        ~first:(rounded (first cached) : Tensor.t)
        ~predictions:(Tensor.argmax cached ~dim:2 : Tensor.t)];
  [%expect
    {|
    ((all_logits_match true)
     (shape (1 5 7))
     (first (-0.32129 0.34192 0.32431 -0.33905 -0.32731 0.33615 0.33029))
     (predictions ((1 4 4 3 3))))
    |}];
  let ~full:other, ~cached:_ = Decoder.compare_logits config model ~ids:[ 6; 0 ] in
  require (Tensor.allclose (first full) (first other));
  print_s [%sexp (rounded (first other) : Tensor.t)];
  [%expect {| (-0.32129 0.34192 0.32431 -0.33905 -0.32731 0.33615 0.33029) |}]
;;

let%expect_test "greedy decoding prefills a prompt and respects capacity" =
  let generate = Decoder.generate config model ~prompt:[ 6; 4 ] in
  print_s [%sexp (generate ~length:4 : int list)];
  [%expect {| (4 3 6 1) |}];
  require_does_raise (fun () -> generate ~length:5);
  [%expect
    {|
    (Invalid_argument
     "Expected a nonempty prompt and enough cache space to generate tokens")
    |}];
  require_does_raise (fun () -> Decoder.generate config model ~prompt:[ 7 ] ~length:1);
  [%expect {| (Invalid_argument "index 7 out of bounds for size 7") |}]
;;

let%expect_test "reject mismatched named weights before inference" =
  let key = "model.layers.0.self_attn.v_proj.weight" in
  let replace data = Model.of_tensors_exn config (Map.set tensors ~key ~data) in
  require_does_raise (fun () -> replace (Tensor.zeros ~dims:[: 4; 8 :]));
  [%expect
    {|
    ("Unexpected Llama weight"
      (name model.layers.0.self_attn.v_proj.weight)
      (expected ((dims (4 8)) (type_ Float32)))
      (actual ((dims (4 8)) (type_ Float))))
    |}];
  require_does_raise (fun () -> replace (Tensor.transpose (Map.find_exn tensors key)));
  [%expect
    {|
    ("Unexpected Llama weight"
      (name model.layers.0.self_attn.v_proj.weight)
      (expected ((dims (4 8)) (type_ Float32)))
      (actual ((dims (8 4)) (type_ Float32))))
    |}];
  let missing = Map.remove tensors key in
  let extra = Map.set missing ~key:"unexpected" ~data:(Map.find_exn tensors key) in
  require_does_raise (fun () -> Model.of_tensors_exn config extra);
  [%expect {| ("Missing Llama weight" (name model.layers.0.self_attn.v_proj.weight)) |}];
  require_does_raise (fun () -> Model.of_tensors_exn config missing);
  [%expect
    {|
    ("Unexpected number of Llama weights"
      (count  11)
      (layers 1))
    |}]
;;
