open! Core

type t =
  { width : int
  ; layers : int
  ; heads : int
  ; kv_heads : int
  ; depth : int
  ; intermediate : int
  ; vocabulary : int
  ; context : int
  ; eps : float
  ; theta : float
  }

let parse json =
  (* Keep integer tokens until checked conversion. Parsing directly into a machine integer
     can wrap an oversized dimension before the positivity check. *)
  let module Json = Yojson.Raw.Util in
  let check ?(settings = json) name expected =
    let actual = Json.member name settings in
    let matches =
      match actual, expected with
      | `Null, `Null -> true
      | `Bool x, `Bool y -> Bool.equal x y
      | `Intlit n, `Int expected -> String.equal n (Int.to_string expected)
      | `Stringlit s, `String _ ->
        Yojson.Basic.equal (Yojson.Basic.from_string s) expected
      | _ -> false
    in
    if not matches
    then
      raise_s
        [%message
          "Unsupported Llama setting"
            (name : string)
            ~expected:(Yojson.Basic.to_string expected : string)
            ~actual:(Yojson.Raw.to_string actual : string)]
  in
  check "model_type" (`String "llama");
  check "hidden_act" (`String "silu");
  List.iter [ "mlp_bias"; "attention_bias"; "tie_word_embeddings" ] ~f:(fun name ->
    check name (`Bool false));
  check "sliding_window" `Null;
  check "rope_scaling" `Null;
  let positive name =
    let value = Json.member name json in
    let n =
      match value with
      | `Intlit s -> int_of_string_opt s
      | _ -> None
    in
    match n with
    | Some n when n > 0 -> n
    | _ ->
      raise_s
        [%message
          "Expected a positive dimension representable as an int"
            (name : string)
            ~value:(Yojson.Raw.to_string value : string)]
  in
  let width = positive "hidden_size" in
  let heads = positive "num_attention_heads" in
  let kv_heads = positive "num_key_value_heads" in
  if width % heads <> 0 || heads % kv_heads <> 0
  then
    raise_s
      [%message "Incompatible head counts" (width : int) (heads : int) (kv_heads : int)];
  let depth = width / heads in
  if depth % 2 <> 0 then invalid_arg "Rotary embeddings require even head depth";
  (match Json.member "head_dim" json with
   | `Null -> ()
   | _ -> check "head_dim" (`Int depth));
  let number = function
    | `Floatlit s | `Intlit s -> Float.of_string s
    | _ -> invalid_arg "Expected a numeric Llama setting"
  in
  let check_full_depth options =
    match Json.member "partial_rotary_factor" options with
    | `Null -> ()
    | factor when Float.equal (number factor) 1. -> ()
    | _ -> invalid_arg "Expected full-depth rotary embeddings"
  in
  check_full_depth json;
  let rope =
    match Json.member "rope_parameters" json with
    | `Null -> json
    | params ->
      check_full_depth params;
      check ~settings:params "rope_type" (`String "default");
      params
  in
  let positive_float options name =
    let value = Json.member name options |> number in
    let rounded = Float32.of_float value in
    if not (Float32.is_finite rounded && Float32.(rounded > 0.0s))
    then invalid_argf "Expected finite positive Float32 %s" name ();
    value
  in
  { width
  ; layers = positive "num_hidden_layers"
  ; heads
  ; kv_heads
  ; depth
  ; intermediate = positive "intermediate_size"
  ; vocabulary = positive "vocab_size"
  ; context = positive "max_position_embeddings"
  ; eps = positive_float json "rms_norm_eps"
  ; theta = positive_float rope "rope_theta"
  }
;;

let load_exn path = Yojson.Raw.from_file path |> parse
