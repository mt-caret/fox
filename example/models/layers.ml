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

let%fox linear
  ?(bias : (bool[@static]) = true)
  ~(seed : (int[@static]))
  ~width:(out : (int[@static]))
  (params : (params[@static]))
  (x : (Value.t[@shape prefix @ [ inputs ]]))
  : (Value.t[@shape prefix @ [ out ]])
  =
  let weight = params ~seed [: width x; out :] in
  let bias =
    match bias with
    | true -> Some (params ~seed:(seed + 1) [: out :])
    | false -> None
  in
  (Fox_nn.linear () [@fox]) ?bias ~weight x
;;

let%fox norm
  ~(params : (params[@static]))
  ~(seed : (int[@static]))
  (x : (Value.t[@shape prefix @ [ channels ]]))
  : (Value.t[@shape prefix @ [ channels ]])
  =
  let dims = [: width x :] in
  let weight =
    Value.add (Value.broadcast (Value.scalar_like x 1.) ~dims) (params ~seed dims)
  in
  let bias = params ~seed:(seed + 1) dims in
  (Fox_nn.layer_norm () [@fox]) ~weight ~bias x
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
  (Fox_nn.scaled_dot_product_attention ~causal () [@fox]) ~query:q ~key:k ~value:v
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
  let normalized = (norm ~params ~seed [@fox]) x in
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
      (norm ~params ~seed:(seed + 10) [@fox]) x
      |> (attention ~params ~seed:(seed + 12) ~heads ~key_bias ~causal:false [@fox])
           ~context
      |> Value.add x
  in
  let width = width x in
  (norm ~params ~seed:(seed + 20) [@fox]) x
  |> (linear ~seed:(seed + 22) ~width:(4 * width) params [@fox])
  |> (Fox_nn.gelu ~approximate:true () [@fox])
  |> (linear ~seed:(seed + 24) ~width params [@fox])
  |> Value.add x
[@@requires width mod heads = 0]
;;

let%expect_test "attention validates head depth and shared batch before projection" =
  let params ~seed:_ _ = failwith "unexpected parameter lookup" in
  let x = weight ~seed:1 [: 2; 5; 8 :] in
  let invalid ~heads ~context =
    Expect_test_helpers_core.require_does_raise (fun () ->
      eval ~f:(fun () ->
        (attention ~params ~seed:1 ~heads ~key_bias:true ~causal:false [@fox]) ~context x))
  in
  invalid ~heads:3 ~context:x;
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function attention"
     ("Fox requirement failed"
       (lhs (
         Mod
         (Var   width)
         (Const 3)))
       (relation Equal)
       (rhs (Const 0))
       (left  2)
       (right 0)))
    |}];
  invalid ~heads:2 ~context:(weight ~seed:2 [: 1; 5; 8 :]);
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function attention"
     ("Fox shape mismatch"
       (path x)
       (axis 0)
       (dim (Var batch))
       (expected 1)
       (actual   2)))
    |}]
;;
