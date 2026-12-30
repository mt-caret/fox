open! Core
open! Ox
open! Fox_core

type t =
  { attention_gain : Value.t [@shape [ width ]]
  ; qkv : Value.t [@shape [ width; 3 * width ]]
  ; project : Value.t [@shape [ width; width ]]
  ; mlp_gain : Value.t [@shape [ width ]]
  ; up : Value.t [@shape [ width; 2 * hidden ]]
  ; down : Value.t [@shape [ hidden; width ]]
  }
[@@deriving fox]

let create ~width ~residuals rng =
  let hidden = Int.round_up ~to_multiple_of:8 (((8 * width) + 2) / 3) in
  { attention_gain = Layers.gain width
  ; qkv = Layers.weight ~inputs:width ~outputs:(3 * width) rng
  ; project = Layers.weight ~residuals ~inputs:width ~outputs:width rng
  ; mlp_gain = Layers.gain width
  ; up = Layers.weight ~inputs:width ~outputs:(2 * hidden) rng
  ; down = Layers.weight ~residuals ~inputs:hidden ~outputs:width rng
  }
;;

let%fox forward
  ~(heads : (int[@static]))
  ~(products : (Layers.products[@static]))
  ~(fused_attention : (bool[@static]))
  ~(rotary : Fox_nn.Rotary.t)
  ({ attention_gain; qkv; project; mlp_gain; up; down } : t)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let dims = Value.dims x in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let width = dims.:(2) in
  let depth = width / heads in
  let linear = Layers.linear ~products [@fox] in
  let norm = Layers.norm [@fox] in
  let packed = norm ~weight:attention_gain x |> linear ~weight:qkv in
  let head i =
    Value.slice packed ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
    |> Value.reshape ~dims:[: batch; time; heads; depth :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  (* The released one-stage model rotates just the first half of each head. *)
  let rotate x =
    let half = depth / 2 in
    let left = Value.slice x ~dim:3 ~start:0 ~stop:half in
    let right = Value.slice x ~dim:3 ~start:half ~stop:depth in
    let left = (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) rotary left in
    Value.concat [ left; right ] ~dim:3
  in
  let query = rotate (head 0) in
  let key = rotate (head 1) in
  let value = head 2 in
  let attention =
    (* cuDNN needs at least two positions for the pullback. *)
    if fused_attention && time >= 2
    then (
      let pack x =
        Value.permute x ~axes:[: 0; 2; 1; 3 :]
        |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
      in
      let packed = Value.concat [ pack query; pack key; pack value ] ~dim:2 in
      let attended =
        (Fox_nn.fused_causal_attention ~dropout:0. [@fox]) (Value.cast packed Bfloat16)
      in
      Value.cast attended Float32)
    else
      (Fox_nn.scaled_dot_product_attention ~causal:true ~precision:`Highest () [@fox])
        ~query
        ~key
        ~value
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  in
  let attended = Value.reshape attention ~dims |> linear ~weight:project |> Value.add x in
  let hidden = (Value.dims down).:(0) in
  let both = norm ~weight:mlp_gain attended |> linear ~weight:up in
  let gate = Value.slice both ~dim:2 ~start:0 ~stop:hidden |> Value.silu in
  let values = Value.slice both ~dim:2 ~start:hidden ~stop:(2 * hidden) in
  Value.mul gate values |> linear ~weight:down |> Value.add attended
;;
