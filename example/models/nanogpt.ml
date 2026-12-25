open! Core
open! Fox_core

let vocab_size = 6
let width = 8
let prompt = [: 1; 4; 1; 2 :]
let positions = Layers.weight ~seed:2 [: 1; 8; width :]

let token_ids tokens =
  Tensor.indices tokens
  |> Tensor.reshape ~dims:[: 1; Iarray.length tokens :]
  |> Value.of_tensor
;;

let forward (embedding, tokens) =
  let time = (Value.dims tokens).:(1) in
  let words = Value.gather embedding ~dim:0 ~indices:tokens in
  let positions = Value.slice positions ~dim:1 ~start:0 ~stop:time in
  let hidden =
    Value.add words positions
    |> Layers.block ~seed:10 ~heads:2 ~causal:true
    |> Layers.norm ~seed:40
  in
  (* Tying the weights sends gradients through both the lookup and the readout. *)
  Value.matmul hidden (Value.transpose embedding)
;;

(* PyTorch float64 reference using causal scaled_dot_product_attention, layer_norm and
   gelu with the tanh approximation. Each row predicts the next token. *)
let expected =
  Tensor.of_list2_exn
    Float
    [ [ 0.6457875264989860
      ; 0.7913238965141631
      ; -0.0639866321243647
      ; 0.3863542106443567
      ; -0.4601006221307248
      ; -0.6231681813462164
      ]
    ; [ 0.6899364141589326
      ; -0.6455550117073734
      ; -0.1932164512474988
      ; 0.2847928748509457
      ; 0.7413284384058898
      ; 0.1207601878086770
      ]
    ; [ 0.5281928505085660
      ; 0.4510984552362567
      ; -0.0746231068814294
      ; 0.2836790208731562
      ; -0.2396454350191090
      ; -0.5502091632855237
      ]
    ; [ 0.1124335065668877
      ; -0.4272747321094579
      ; 0.0950557634655681
      ; 0.1777540962527838
      ; 0.6399193523442968
      ; 0.1942216078754831
      ]
    ]
  |> Tensor.reshape ~dims:[: 1; Iarray.length prompt; vocab_size :]
;;

let example : (Value.t * Value.t) Model.t =
  { summary = "nanoGPT with causal self-attention and tied token embeddings"
  ; input = Layers.weight ~seed:1 [: vocab_size; width :], token_ids prompt
  ; forward
  ; expected
  }
;;

let logits tokens =
  let embedding, _ = example.input in
  eval ~f:(fun () -> example.forward (embedding, token_ids tokens)) |> Value.to_tensor_exn
;;

let%test_unit "later tokens leave each prefix's logits unchanged" =
  let full = logits prompt in
  let changed = logits (Iarray.set prompt (Iarray.length prompt - 1) 5) in
  assert (not (Tensor.allclose full changed));
  List.range 1 (Iarray.length prompt)
  |> List.iter ~f:(fun len ->
    let tokens = Iarray.sub prompt ~pos:0 ~len in
    let prefix = logits tokens in
    List.iter [ full; changed ] ~f:(fun logits ->
      let with_suffix = Tensor.slice logits ~dim:1 ~start:0 ~stop:len in
      if not (Tensor.allclose prefix with_suffix)
      then
        raise_s
          [%message (tokens : int iarray) (prefix : Tensor.t) (with_suffix : Tensor.t)]))
;;

let%expect_test "greedy decoding appends the most likely token at the final position" =
  let append_token tokens =
    let logits = logits tokens in
    let last = Iarray.length tokens - 1 in
    let score id = Tensor.get_exn Float logits [: 0; last; id :] in
    let next =
      List.range 0 vocab_size
      |> List.max_elt ~compare:(fun i j -> Float.compare (score i) (score j))
      |> Option.value_exn
    in
    Iarray.append tokens [: next :]
  in
  Fn.apply_n_times ~n:4 append_token prompt |> [%sexp_of: int iarray] |> print_s;
  [%expect {| (1 4 1 2 4 0 0 0) |}]
;;

let%test_unit "every position matches the PyTorch reference" =
  let actual = eval ~f:(fun () -> example.forward example.input) |> Value.to_tensor_exn in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;
