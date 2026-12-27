open! Core
open! Fox_core
open! Fox_datasets

let width = 8
let heads = 2
let vocab = 6
let prompt = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 3L; 1L ] ])

let audio =
  Tensor.init Float ~dims:[: 1; 8; 4 :] ~f:(fun index ->
    let frame = Int.to_float (index.:(1) + 1) in
    let mel = Int.to_float (index.:(2) + 1) in
    Float.log (1.1 +. Float.sin (frame *. mel *. 0.5)))
  |> Value.of_tensor
;;

(* Each row contains three adjacent frames in time-major order. Projecting all rows with
   the same weights implements a width-three convolution. *)
let%fox conv1d
  ~(width : (int[@static]))
  ~(seed : (int[@static]))
  ~(stride : (int[@static]))
  (params : (Layers.params[@static]))
  (x : (Value.t[@shape [ batch; frames; channels ]]))
  : (Value.t[@shape [ batch; (frames + stride - 1) / stride; width ]])
  =
  if stride <= 0 then invalid_arg "Whisper.conv1d: stride must be positive";
  let dims = Value.dims x in
  let batch = dims.:(0)
  and frames = dims.:(1)
  and channels = dims.:(2) in
  let pad =
    Tensor.zeros_of_shape { type_ = Value.type_ x; dims = [: batch; 1; channels :] }
    |> Value.of_tensor
  in
  let steps = Int.round_up frames ~to_multiple_of:stride / stride in
  let indices = Iarray.init (3 * steps) ~f:(fun i -> (i / 3 * stride) + (i % 3)) in
  let windows : (Value.t[@shape [ batch; (frames + stride - 1) / stride; 3 * channels ]]) =
    Value.concat [ pad; x; pad ] ~dim:1
    |> Value.gather ~dim:1 ~indices:(Value.indices indices)
    |> Value.reshape ~dims:[: batch; steps; 3 * channels :]
  in
  (Layers.linear ~seed ~width params [@fox]) windows |> Layers.gelu
;;

let%fox audio_positions (x : (Value.t[@shape [ batch; frames; width ]]))
  : (Value.t[@shape [ batch; frames; width ]])
  =
  let dims = Value.dims x in
  let width = dims.:(2) in
  let half = width / 2 in
  let increment = Float.log 10_000. /. Int.to_float (half - 1) in
  let position index =
    let time = Int.to_float index.:(1)
    and channel = index.:(2) in
    let frequency = Float.exp (-.increment *. Int.to_float (channel % half)) in
    let angle = time *. frequency in
    if channel < half then Float.sin angle else Float.cos angle
  in
  let positions =
    let dims = [: 1; dims.:(1); width :] in
    match Type.Packed.float_exn (Value.type_ x) with
    | Float -> Tensor.init Float ~dims ~f:position
    | Bfloat16 -> Tensor.init Bfloat16 ~dims ~f:(fun i -> Bfloat16.of_float (position i))
    | Float32 -> Tensor.init Float32 ~dims ~f:(fun i -> Float32.of_float (position i))
  in
  positions |> Value.of_tensor |> Value.broadcast ~dims
;;

let%fox encode
  ~(params : (Layers.params[@static]))
  ~(width : (int[@static]))
  ~(heads : (int[@static]))
  (features : (Value.t[@shape [ batch; frames; bands ]]))
  : (Value.t[@shape [ batch; (frames + 1) / 2; width ]])
  =
  let x =
    features
    |> (conv1d ~width ~seed:1 ~stride:1 params [@fox])
    |> (conv1d ~width ~seed:3 ~stride:2 params [@fox])
  in
  Value.add x ((audio_positions [@fox]) x)
  |> (Layers.block ~key_bias:false ~seed:5 ~heads params [@fox])
  |> Layers.norm ~params ~seed:31
;;

let%fox decode
  ~(params : (Layers.params[@static]))
  ~(width : (int[@static]))
  ~(heads : (int[@static]))
  ~(vocab : (int[@static]))
  ~(tokens : (Value.t[@shape [ batch; time ]]))
  (memory : (Value.t[@shape [ batch; source; width ]]))
  : (Value.t[@shape [ batch; time; vocab ]])
  =
  let embeddings = params ~seed:33 [: vocab; width :] in
  let time = (Value.dims tokens).:(1) in
  let words = Fox_nn.embedding ~weight:embeddings tokens in
  let positions =
    params ~seed:34 [: 1; time; width :] |> Value.broadcast ~dims:(Value.dims words)
  in
  let hidden =
    Value.add words positions
    |> (Layers.block ~causal:true ~key_bias:false ~seed:35 ~heads params [@fox]) ~memory
    |> Layers.norm ~params ~seed:61
  in
  Fox_nn.linear ~weight:(Value.transpose embeddings) hidden
;;

let%fox forward
  ~(width : (int[@static]))
  ~(heads : (int[@static]))
  ~(vocab : (int[@static]))
  ~(params : (Layers.params[@static]))
  ((features, tokens) :
    (Value.t[@shape [ batch; frames; bands ]]) * (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocab ]])
  =
  (encode ~params ~width ~heads [@fox]) features
  |> (decode ~params ~width ~heads ~vocab [@fox]) ~tokens
;;

let forward ~width ~heads ~vocab ~params = forward ~width ~heads ~vocab ~params [@fox]

(* Float64 logits from PyTorch 2.7.1 using conv1d and scaled_dot_product_attention. *)
let expected =
  Tensor.of_list2_exn
    Float
    [ [ -0.63504892244372635
      ; 0.036726908282373259
      ; -0.5965281692293295
      ; -0.48396013252269465
      ; 0.15367124110737074
      ; -0.27462605814616586
      ]
    ; [ -0.077230606530427903
      ; -0.35240354250183437
      ; -0.34000847782032007
      ; 0.12466850070713287
      ; 0.0067293075121552248
      ; 0.42143320311777033
      ]
    ; [ -0.45180477068500013
      ; 0.0020969208895406377
      ; -0.90837840660909897
      ; -0.69787548322855586
      ; 0.059657443620771133
      ; -0.57378122667053177
      ]
    ]
  |> Tensor.reshape ~dims:[: 1; 3; 6 :]
;;

let example : (Value.t * Value.t) Model.t =
  { summary = "Whisper with a convolutional audio encoder and a causal text decoder"
  ; input = audio, prompt
  ; forward = forward ~params:Layers.weight ~width ~heads ~vocab
  ; expected
  }
;;

let training : (Value.t * Value.t) Training.t =
  (* Every ordered pair occurs once, so neither the start token nor the first
     teacher-forced token predicts the next tone without the audio. *)
  let bands = 4 in
  let size = bands * bands in
  let tone row time = if time = 0 then row / bands else row % bands in
  let targets =
    Tensor.init Int64 ~dims:[: size; 2 :] ~f:(fun i ->
      Int64.of_int (1 + tone i.:(0) i.:(1)))
    |> Training.labels ~classes:vocab
  in
  let tokens =
    Tensor.init Int64 ~dims:[: size; 2 :] ~f:(fun i ->
      if i.:(1) = 0 then 0L else Int64.of_int (1 + tone i.:(0) 0))
    |> Value.of_tensor
  in
  let batch seed =
    let rng = Splittable_random.of_int seed in
    let audio =
      Tensor.init Float32 ~dims:[: size; 8; bands :] ~f:(fun i ->
        let signal = if tone i.:(0) (i.:(1) / 4) = i.:(2) then 3. else 0. in
        Float32.of_float (signal +. Splittable_random.float rng ~lo:(-0.1) ~hi:0.1))
      |> Value.of_tensor
    in
    (audio, tokens), targets
  in
  let train = batch 1 in
  { forward = forward ~width ~heads ~vocab
  ; train = (fun _ -> train)
  ; validation = batch 2
  ; steps = 60
  ; learning_rate = 0.01
  }
;;

let dataset () : (Value.t * Value.t) Training.t =
  let train, validation =
    Datasets.digits ()
    |> List.partition_map ~f:(fun { label; samples; validation } ->
      let example = Audio_features.of_samples samples, label in
      match validation with
      | false -> First example
      | true -> Second example)
  in
  let classes = 10 in
  let batch examples =
    let size = Array.length examples in
    let dims = [: size; Audio_features.frames; Audio_features.bands :] in
    let features =
      Tensor.init Float32 ~dims ~f:(fun i ->
        let audio, _ = examples.(i.:(0)) in
        Float32.of_float audio.(i.:(1)).(i.:(2)))
      |> Value.of_tensor
    in
    (* Two extra token IDs stand for start-of-transcript and transcribe. *)
    let tokens =
      Tensor.init Int64 ~dims:[: size; 2 :] ~f:(fun i -> Int64.of_int (classes + i.:(1)))
      |> Value.of_tensor
    in
    let targets =
      Tensor.init Int64 ~dims:[: size; 1 :] ~f:(fun i ->
        Int64.of_int (snd examples.(i.:(0))))
      |> Training.labels ~classes
    in
    (features, tokens), targets
  in
  let train = Array.of_list train in
  let minibatch step =
    let rng = Splittable_random.of_int step in
    Array.init 32 ~f:(fun _ ->
      train.(Splittable_random.int rng ~lo:0 ~hi:(Array.length train - 1)))
    |> batch
  in
  let%fox predict
    ~(classes : (int[@static]))
    ~(params : (Layers.params[@static]))
    (input : (Value.t[@shape [ batch; frames; bands ]]) * (Value.t[@shape [ batch; 2 ]]))
    : (Value.t[@shape [ batch; 1; classes ]])
    =
    forward ~width:32 ~heads:4 ~vocab:(classes + 2) ~params input
    |> Value.slice ~dim:1 ~start:1 ~stop:2
    |> Value.slice ~dim:2 ~start:0 ~stop:classes
  in
  { forward = (fun ~params -> predict ~classes ~params [@fox])
  ; train = minibatch
  ; validation = batch (Array.of_list validation)
  ; steps = 300
  ; learning_rate = 0.003
  }
;;

let%test_unit "striding an odd number of frames keeps the last padded window" =
  let x = Layers.weight ~seed:23 [: 2; 5; 3 :] in
  let run stride =
    let conv = conv1d ~width:4 ~seed:1 ~stride Layers.weight in
    eval ~f:(fun () -> (conv [@fox]) x) |> Value.to_tensor_exn
  in
  let expected = Tensor.gather (run 1) ~dim:1 ~indices:(Tensor.indices [: 0; 2; 4 :]) in
  let actual = run 2 in
  [%test_eq: int iarray] (Tensor.dims actual) [: 2; 3; 4 :];
  assert (Tensor.allclose actual expected)
;;

let%test_unit "changing the last prompt token preserves all earlier predictions" =
  let predict tokens =
    eval ~f:(fun () -> example.forward (audio, tokens)) |> Value.to_tensor_exn
  in
  let last = (Value.dims prompt).:(1) - 1 in
  let logits = predict prompt in
  let changed =
    predict (Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 3L; 4L ] ]))
  in
  let prefix x = Tensor.slice x ~dim:1 ~start:0 ~stop:last in
  assert (Tensor.allclose (prefix logits) (prefix changed));
  assert (not (Tensor.allclose logits changed))
;;

let%test_unit "text predictions depend on the audio" =
  let logits x = eval ~f:(fun () -> example.forward (x, prompt)) |> Value.to_tensor_exn in
  let zeros = Tensor.zeros ~dims:(Value.dims audio) |> Value.of_tensor in
  assert (not (Tensor.allclose (logits audio) (logits zeros)))
;;

let%test_unit "every position matches the PyTorch reference" =
  let actual = eval ~f:(fun () -> example.forward example.input) |> Value.to_tensor_exn in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;
