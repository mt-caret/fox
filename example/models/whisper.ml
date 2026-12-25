open! Core
open! Fox_core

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
let conv1d ~seed ~stride x =
  let dims = Value.dims x in
  let batch = dims.:(0)
  and frames = dims.:(1)
  and channels = dims.:(2) in
  let pad = Tensor.zeros ~dims:[: batch; 1; channels :] |> Value.of_tensor in
  let steps = Int.round_up frames ~to_multiple_of:stride / stride in
  let indices = Iarray.init (3 * steps) ~f:(fun i -> (i / 3 * stride) + (i % 3)) in
  Value.concat [ pad; x; pad ] ~dim:1
  |> Value.gather ~dim:1 ~indices:(Value.indices indices)
  |> Value.reshape ~dims:[: batch; steps; 3 * channels :]
  |> Layers.linear ~seed ~width
  |> Layers.gelu
;;

let audio_positions steps =
  let half = width / 2 in
  let increment = Float.log 10_000. /. Int.to_float (half - 1) in
  Tensor.init Float ~dims:[: 1; steps; width :] ~f:(fun index ->
    let time = Int.to_float index.:(1)
    and channel = index.:(2) in
    let frequency = Float.exp (-.increment *. Int.to_float (channel % half)) in
    let angle = time *. frequency in
    if channel < half then Float.sin angle else Float.cos angle)
  |> Value.of_tensor
;;

let encode features =
  let x = features |> conv1d ~seed:1 ~stride:1 |> conv1d ~seed:3 ~stride:2 in
  Value.add x (audio_positions (Value.dims x).:(1))
  |> Layers.block ~seed:5 ~heads ~key_bias:false
  |> Layers.norm ~seed:31
;;

let decode memory ~tokens =
  let embeddings = Layers.weight ~seed:33 [: vocab; width :] in
  let time = (Value.dims tokens).:(1) in
  let hidden =
    Value.gather embeddings ~dim:0 ~indices:tokens
    |> Value.add (Layers.weight ~seed:34 [: 1; time; width :])
    |> Layers.block ~seed:35 ~heads ~causal:true ~memory ~key_bias:false
    |> Layers.norm ~seed:61
  in
  Value.matmul hidden (Value.transpose embeddings)
;;

let forward (features, tokens) = decode (encode features) ~tokens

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
  { summary = "Whisper encoder and causal decoder on synthetic log-mel features"
  ; input = audio, prompt
  ; forward
  ; expected
  }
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
  let logits x = eval ~f:(fun () -> forward (x, prompt)) |> Value.to_tensor_exn in
  let zeros = Tensor.zeros ~dims:(Value.dims audio) |> Value.of_tensor in
  assert (not (Tensor.allclose (logits audio) (logits zeros)))
;;

let%test_unit "every position matches the PyTorch reference" =
  let actual = eval ~f:(fun () -> example.forward example.input) |> Value.to_tensor_exn in
  if not (Tensor.allclose actual expected)
  then raise_s [%message (expected : Tensor.t) (actual : Tensor.t)]
;;
