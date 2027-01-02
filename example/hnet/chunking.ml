open! Core
open! Ox
open! Fox_core

let%fox fill ~(value : (float[@static])) (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.broadcast (Value.scalar_like x value) ~dims:(Value.dims x)
;;

module Router = struct
  type t =
    { query : Value.t [@shape [ width; width ]]
    ; key : Value.t [@shape [ width; width ]]
    }
  [@@deriving fox]

  let create ~width =
    let eye () =
      Tensor.init Float32 ~dims:[: width; width :] ~f:(fun ix ->
        if ix.:(0) = ix.:(1) then 1.s else 0.s)
      |> Value.of_tensor
    in
    { query = eye (); key = eye () }
  ;;

  let%fox project
    ~(weight : (Value.t[@shape [ width; width ]]))
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let y = (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight x in
    let squared_norm = Value.sum ~dims:(`Just [ 2 ]) ~keep_dims:true (Value.mul y y) in
    (* Clamp before sqrt so a zero projection has a finite derivative. *)
    let norm =
      Value.maximum squared_norm ((fill ~value:1e-24 [@fox]) squared_norm)
      |> Value.sqrt
      |> Value.broadcast ~dims:(Value.dims y)
    in
    Value.div y norm
  ;;

  let%fox probabilities
    ({ query; key } : t)
    (x : (Value.t[@shape [ batch; bytes; width ]]))
    : (Value.t[@shape [ batch; bytes ]])
    =
    let dims = Value.dims x in
    let bytes = dims.:(1) in
    if bytes < 1 then invalid_arg "H-Net needs at least one byte";
    let first = Value.broadcast (Value.scalar_like x 1.) ~dims:[: dims.:(0); 1 :] in
    if bytes = 1
    then first
    else (
      let q =
        (project [@fox]) ~weight:query (Value.slice x ~dim:1 ~start:0 ~stop:(bytes - 1))
      in
      let k = (project [@fox]) ~weight:key (Value.slice x ~dim:1 ~start:1 ~stop:bytes) in
      let cosine = Value.sum ~dims:(`Just [ 2 ]) (Value.mul q k) in
      let one = (fill ~value:1. [@fox]) cosine in
      let p = Value.scale (Value.sub one cosine) 0.5 in
      let p = Value.maximum p ((fill ~value:0. [@fox]) p) |> Value.minimum one in
      Value.concat [ first; p ] ~dim:1)
  ;;
end

let%fox boundaries (p : (Value.t[@shape [ batch; bytes ]]))
  : (Value.t[@shape [ batch; bytes ]])
  =
  Value.gt p ((fill ~value:0.5 [@fox]) p)
;;

let%fox required_slots (boundaries : (Value.t[@shape [ batch; bytes ]]))
  : (Value.t[@shape []])
  =
  Value.cast boundaries Int64 |> Value.sum ~dims:(`Just [ 1 ]) |> Value.max
;;

let%fox ratio_loss
  ~(target : (float[@static]))
  ~(boundaries : (Value.t[@shape [ batch; bytes ]]))
  (p : (Value.t[@shape [ batch; bytes ]]))
  : (Value.t[@shape []])
  =
  if not Float.(target > 1. && is_finite target)
  then invalid_arg "Expected a finite compression target greater than one";
  let actual = Value.cast boundaries Float32 |> Value.mean in
  let expected = Value.mean p in
  let one = Value.scalar_like expected 1. in
  let kept = Value.scale (Value.mul actual expected) (target -. 1.) in
  let skipped = Value.O.((one - actual) * (one - expected)) in
  Value.scale (Value.add kept skipped) (target /. (target -. 1.))
;;

type t =
  { chunk_ids : Value.t [@shape [ batch; bytes ]]
  ; confidence : Value.t [@shape [ batch; bytes ]]
  ; smoothing : Value.t [@shape [ batch; bytes ]]
  }
[@@deriving fox]

let%fox rows
  ~(indices : (Value.t[@shape [ batch; count ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; count; width ]])
  =
  let batch = (Value.dims x).:(0) in
  let width = (Value.dims x).:(2) in
  let count = (Value.dims indices).:(1) in
  let indices =
    Value.reshape indices ~dims:[: batch; count; 1 :]
    |> Value.broadcast ~dims:[: batch; count; width :]
  in
  Value.take_along_axis x ~dim:1 ~indices
;;

let%fox compact
  ~(slots : (int[@static]))
  ~(boundaries : (Value.t[@shape [ batch; bytes ]]))
  ~(probabilities : (Value.t[@shape [ batch; bytes ]]))
  (x : (Value.t[@shape [ batch; bytes; width ]]))
  : routing:t * chunks:(Value.t[@shape [ batch; slots; width ]])
  =
  let boundaries_i64 = Value.cast boundaries Int64 in
  (* Stable descending order puts boundaries first without changing their order. *)
  let positions = Value.argsort ~descending:true boundaries_i64 ~dim:1 in
  let indices = Value.slice positions ~dim:1 ~start:0 ~stop:slots in
  let chunks = (rows [@fox]) ~indices x in
  let smoothing = Value.take_along_axis probabilities ~dim:1 ~indices:positions in
  let chunk_ids =
    let ones = Value.broadcast (Value.of_i64 #1L) ~dims:(Value.dims boundaries) in
    Value.sub (Value.cumsum boundaries_i64 ~dim:1) ones
  in
  let confidence =
    let complement = Value.sub ((fill ~value:1. [@fox]) probabilities) probabilities in
    Value.select ~mask:boundaries ~on_true:probabilities ~on_false:complement
  in
  ~routing:{ chunk_ids; smoothing; confidence }, ~chunks
;;

let%fox smooth
  ~(p : (Value.t[@shape [ batch; slots ]]))
  (x : (Value.t[@shape [ batch; slots; width ]]))
  : (Value.t[@shape [ batch; slots; width ]])
  =
  let batch = (Value.dims p).:(0) in
  let slots = (Value.dims p).:(1) in
  let p =
    Value.maximum p ((fill ~value:1e-4 [@fox]) p)
    |> Value.minimum ((fill ~value:0.9999 [@fox]) p)
    |> Value.reshape ~dims:[: batch; slots; 1 :]
  in
  let weight a = Value.broadcast a ~dims:(Value.dims x) in
  (* Each slot applies z -> a*z + b. Compose adjacent intervals of doubling length so the
     causal EMA needs only ceil(log2 slots) parallel rounds. *)
  let rec scan ~stride ~a ~b =
    if stride >= slots
    then b
    else (
      let previous x =
        let zero = ~before:0, ~after:0 in
        Value.slice x ~dim:1 ~start:0 ~stop:(slots - stride)
        |> Value.pad ~padding:[: zero; ~before:stride, ~after:0; zero :]
      in
      let b = Value.add b (Value.mul (weight a) (previous b)) in
      let a = Value.mul a (previous a) in
      scan ~stride:(stride * 2) ~a ~b)
  in
  let a = Value.sub ((fill ~value:1. [@fox]) p) p in
  scan ~stride:1 ~a ~b:(Value.mul (weight p) x)
;;

let%fox expand
  ({ chunk_ids; smoothing; confidence } : t)
  (chunks : (Value.t[@shape [ batch; slots; width ]]))
  : (Value.t[@shape [ batch; bytes; width ]])
  =
  let p = Value.slice smoothing ~dim:1 ~start:0 ~stop:(Value.dims chunks).:(1) in
  let states = (smooth [@fox]) ~p chunks in
  let expanded = (rows [@fox]) ~indices:chunk_ids states in
  let one = (fill ~value:1. [@fox]) confidence in
  (* Exactly one in the forward pass, with the derivative of the confidence. *)
  let scale = Value.add confidence (Value.stop_gradient (Value.sub one confidence)) in
  let dims = Value.dims expanded in
  let scale =
    Value.reshape scale ~dims:[: dims.:(0); dims.:(1); 1 :] |> Value.broadcast ~dims
  in
  Value.mul scale expanded
;;
