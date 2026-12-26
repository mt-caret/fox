open! Core
open! Fox_core

type params = seed:int -> int iarray -> Value.t

let weight ~seed dims =
  Tensor.init Float ~dims ~f:(fun index ->
    let i = Iarray.foldi index ~init:0 ~f:(fun d n j -> (n * dims.:(d)) + j) in
    let n = ((i + 1) * ((2 * seed) + 1)) + (7 * i * i) + (13 * seed) in
    Float.of_int ((n % 101) - 50) /. 200.)
  |> Value.of_tensor
;;

let width x = Iarray.last_exn (Value.dims x)
let expand ~like x = Value.broadcast x ~dims:(Value.dims like)

let%fox linear
  ?(bias : (bool[@static]) = true)
  ~(seed : (int[@static]))
  ~width:(out : (int[@static]))
  (params : (params[@static]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ out ]])
  =
  let projected = Value.matmul x (params ~seed [: width x; out :]) in
  match bias with
  | false -> projected
  | true ->
    let bias = params ~seed:(seed + 1) [: out :] |> expand ~like:projected in
    Value.add projected bias
;;

let norm ~params ~seed x =
  let broadcast = expand ~like:x in
  let mean v = Value.mean v ~dims:(`Just [ -1 ]) ~keep_dims:true in
  let centered = Value.sub x (broadcast (mean x)) in
  let variance = mean (Value.mul centered centered) in
  let epsilon = Value.scalar_like x 1e-5 |> expand ~like:variance in
  let stdev = Value.sqrt (Value.add variance epsilon) in
  let normalized = Value.div centered (broadcast stdev) in
  let gain =
    Value.add
      (broadcast (Value.scalar_like x 1.))
      (broadcast (params ~seed [: width x :]))
  in
  let bias = params ~seed:(seed + 1) [: width x :] |> broadcast in
  Value.O.((normalized * gain) + bias)
;;

let gelu x =
  (* (1 + tanh z) / 2 = sigmoid (2z). *)
  let cube = Value.O.(x * x * x) in
  let z = Value.add x (Value.scale cube 0.044715) in
  Value.mul x (Value.sigmoid (Value.scale z (Float.sqrt (8. /. Float.pi))))
;;

let mask_future scores =
  let dims = Value.dims scores in
  let mask =
    Tensor.init Bool ~dims ~f:(fun index -> index.:(3) <= index.:(2)) |> Value.of_tensor
  in
  let on_false = Value.broadcast (Value.scalar_like scores Float.neg_infinity) ~dims in
  Value.select ~mask ~on_true:scores ~on_false
;;

let%fox attention
  ~(params : (params[@static]))
  ~(seed : (int[@static]))
  ~(heads : (int[@static]))
  ~(key_bias : (bool[@static]))
  ~(causal : (bool[@static]))
  ~(context : (Value.t[@shape [ batch; source; context_width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let dims = Value.dims x in
  let batch = dims.:(0)
  and time = dims.:(1)
  and width = width x in
  let depth = width / heads in
  let project ?bias seed value =
    let length = (Value.dims value).:(1) in
    (linear ?bias ~seed ~width params [@fox]) value
    |> Value.reshape ~dims:[: batch; length; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let q = project seed x in
  let k = project ~bias:key_bias (seed + 2) context in
  let v = project (seed + 4) context in
  let scores : (Value.t[@shape [ batch; heads; time; source ]]) =
    Value.matmul q (Value.transpose k)
  in
  let scores = Value.scale scores (1. /. Float.sqrt (Float.of_int depth)) in
  let scores =
    match causal with
    | true -> mask_future scores
    | false -> scores
  in
  Value.matmul (Value.softmax scores ~dim:(-1)) v
  |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  |> Value.reshape ~dims:[: batch; time; width :]
  |> (linear ~seed:(seed + 6) ~width params [@fox])
[@@requires width mod heads = 0]
;;

let%fox block
  ?(causal : (bool[@static]) = false)
  ?(key_bias : (bool[@static]) = true)
  ~(seed : (int[@static]))
  ~(heads : (int[@static]))
  (params : (params[@static]))
  ?(memory : (Value.t[@shape [ batch; source; memory_width ]]) option)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let normalized = norm ~params ~seed x in
  let self =
    (attention ~params ~seed:(seed + 2) ~heads ~key_bias ~causal [@fox])
      ~context:normalized
      normalized
  in
  let x = Value.add x self in
  let x =
    match memory with
    | None -> x
    | Some context ->
      norm ~params ~seed:(seed + 10) x
      |> (attention ~params ~seed:(seed + 12) ~heads ~key_bias ~causal:false [@fox])
           ~context
      |> Value.add x
  in
  let width = width x in
  norm ~params ~seed:(seed + 20) x
  |> (linear ~seed:(seed + 22) ~width:(4 * width) params [@fox])
  |> gelu
  |> (linear ~seed:(seed + 24) ~width params [@fox])
  |> Value.add x
[@@requires width mod heads = 0]
;;

let%test_unit "attention validates head depth and shared batch before projection" =
  let params ~seed:_ _ = failwith "unexpected parameter lookup" in
  let x = weight ~seed:1 [: 2; 5; 8 :] in
  let check ~heads ~context ~error =
    match
      Or_error.try_with (fun () ->
        eval ~f:(fun () ->
          (attention ~params ~seed:1 ~heads ~key_bias:true ~causal:false [@fox])
            ~context
            x))
    with
    | Ok _ -> failwith "accepted invalid attention shape"
    | Error e -> assert (String.is_substring (Error.to_string_hum e) ~substring:error)
  in
  check ~heads:3 ~context:x ~error:"Fox requirement failed";
  check ~heads:2 ~context:(weight ~seed:2 [: 1; 5; 8 :]) ~error:"Fox shape mismatch"
;;
