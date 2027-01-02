open! Core
open! Fox_core
open! Fox_datasets

let vocab_size = 6
let width = 8
let prompt = [: 1; 4; 1; 2 :]

let token_ids tokens =
  Tensor.indices tokens
  |> Tensor.reshape ~dims:[: 1; Iarray.length tokens :]
  |> Value.of_tensor
;;

let%fox forward
  ~(params : (Layers.params[@static]))
  ~(context : (int[@static]))
  ~(heads : (int[@static]))
  ((~features:embedding, ~indices:tokens) :
    features:(Value.t[@shape [ vocabulary; width ]])
    * indices:(Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let time = (Value.dims tokens).:(1) in
  let words = (Fox_nn.embedding [@fox]) ~weight:embedding tokens in
  let positions =
    params ~seed:2 [: 1; context; (Value.dims embedding).:(1) :]
    |> Value.slice ~dim:1 ~start:0 ~stop:time
    |> Value.broadcast ~dims:(Value.dims words)
  in
  let hidden =
    Value.add words positions
    |> (Layers.block ~causal:true ~seed:10 ~heads params [@fox])
    |> (Layers.norm ~params ~seed:40 [@fox])
  in
  (* Tying the weights sends gradients through both the lookup and the readout. *)
  (Fox_nn.linear () [@fox]) ~weight:(Value.transpose embedding) hidden
[@@requires width mod heads = 0]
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

let example : Model.Indexed.t Model.t =
  { summary = "nanoGPT with causal self-attention and tied token embeddings"
  ; input =
      ( ~features:(Layers.weight ~seed:1 [: vocab_size; width :])
      , ~indices:(token_ids prompt) )
  ; forward = forward ~params:Layers.weight ~context:8 ~heads:2
  ; expected
  }
;;

let%fox predict
  ~(classes : (int[@static]))
  ~(width : (int[@static]))
  ~(context : (int[@static]))
  ~(heads : (int[@static]))
  ~(params : (Layers.params[@static]))
  (tokens : (Value.t[@shape [ batch; context ]]))
  : (Value.t[@shape [ batch; context; classes ]])
  =
  let embedding = params ~seed:1 [: classes; width :] in
  (forward ~params ~context ~heads [@fox]) (~features:embedding, ~indices:tokens)
;;

let batch ~classes ~context ~size ~prompt_length ~token =
  let dims = [: size; context :] in
  let tokens =
    Tensor.init Int64 ~dims ~f:(fun i -> Int64.of_int (token ~row:i.:(0) ~time:i.:(1)))
  in
  let targets =
    Tensor.init Int64 ~dims ~f:(fun i ->
      let time = i.:(1) + 1 in
      if time < prompt_length then -1L else Int64.of_int (token ~row:i.:(0) ~time))
  in
  ~inputs:(Value.of_tensor tokens), ~targets:(Training.labels ~classes targets)
;;

let training : Value.t Training.t =
  (* After the first two tokens, the next counter value is determined by the penultimate
     token. Reserve both phases of the held-out streams for validation. *)
  let context = 8 in
  let counters offsets =
    batch
      ~classes:vocab_size
      ~context
      ~prompt_length:2
      ~size:(vocab_size * Iarray.length offsets)
      ~token:(fun ~row ~time ->
        let offset = if time % 2 = 0 then 0 else offsets.:(row / vocab_size) in
        (row + offset + (time / 2)) % vocab_size)
  in
  let train = counters [: 0; 1; 2; 5 :] in
  { forward = predict ~classes:vocab_size ~width:16 ~context ~heads:2
  ; train = (fun _ -> train)
  ; validation = counters [: 3; 4 :]
  ; steps = 80
  ; learning_rate = 0.01
  }
;;

let dataset () : Value.t Training.t =
  let text = Datasets.shakespeare () in
  let length = String.length text in
  let split = length * 9 / 10 in
  let context = 32 in
  let ids =
    String.prefix text split
    |> String.fold ~init:Char.Set.empty ~f:Set.add
    |> Set.to_list
    |> List.mapi ~f:(fun id c -> c, id)
    |> Char.Map.of_alist_exn
  in
  let classes = Map.length ids in
  let windows starts =
    batch
      ~classes
      ~context
      ~prompt_length:1
      ~size:(Array.length starts)
      ~token:(fun ~row ~time -> Map.find_exn ids text.[starts.(row) + time])
  in
  let train step =
    let rng = Splittable_random.of_int step in
    Array.init 32 ~f:(fun _ -> Splittable_random.int rng ~lo:0 ~hi:(split - context - 1))
    |> windows
  in
  let validation =
    let size = 128 in
    Array.init size ~f:(fun row -> split + (row * (length - split - context) / size))
    |> windows
  in
  { forward = predict ~classes ~width:32 ~context ~heads:4
  ; train
  ; validation
  ; steps = 500
  ; learning_rate = 0.003
  }
;;

let logits tokens =
  let ~features, ~indices:_ = example.input in
  eval ~f:(fun () -> (example.forward [@fox]) (~features, ~indices:(token_ids tokens)))
  |> Value.to_tensor_exn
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
  let actual =
    eval ~f:(fun () -> (example.forward [@fox]) example.input) |> Value.to_tensor_exn
  in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;
