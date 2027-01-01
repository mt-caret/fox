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
  let module Json = Yojson.Basic.Util in
  let check name expected =
    let actual = Json.member name json in
    if not (Yojson.Basic.equal actual expected)
    then
      raise_s
        [%message
          "Unsupported Llama setting"
            (name : string)
            ~expected:(Yojson.Basic.to_string expected : string)
            ~actual:(Yojson.Basic.to_string actual : string)]
  in
  check "model_type" (`String "llama");
  check "hidden_act" (`String "silu");
  List.iter [ "mlp_bias"; "attention_bias"; "tie_word_embeddings" ] ~f:(fun name ->
    check name (`Bool false));
  check "sliding_window" `Null;
  check "rope_scaling" `Null;
  let positive name =
    let n = Json.member name json |> Json.to_int in
    if n <= 0
    then raise_s [%message "Expected positive dimension" (name : string) (n : int)];
    n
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
  let check_full_depth options =
    match Json.member "partial_rotary_factor" options with
    | `Null -> ()
    | factor when Float.equal (Json.to_number factor) 1. -> ()
    | _ -> invalid_arg "Expected full-depth rotary embeddings"
  in
  check_full_depth json;
  let rope =
    match Json.member "rope_parameters" json with
    | `Null -> json
    | params ->
      check_full_depth params;
      if not (String.equal (Json.member "rope_type" params |> Json.to_string) "default")
      then invalid_arg "Expected default rotary embeddings";
      params
  in
  let eps = Json.member "rms_norm_eps" json |> Json.to_number in
  if not (Float.is_finite eps && Float.(eps > 0.))
  then invalid_arg "Expected finite positive rms_norm_eps";
  { width
  ; layers = positive "num_hidden_layers"
  ; heads
  ; kv_heads
  ; depth
  ; intermediate = positive "intermediate_size"
  ; vocabulary = positive "vocab_size"
  ; context = positive "max_position_embeddings"
  ; eps
  ; theta = Json.member "rope_theta" rope |> Json.to_number
  }
;;

let load_exn path = Yojson.Basic.from_file path |> parse
