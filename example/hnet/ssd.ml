open! Core
open! Ox
open! Fox_core

(* [prefix] holds inclusive log decays. State written at j reaches i with factor
   exp(prefix[i] - prefix[j]). Mask before exponentiation because the unused upper
   triangle can overflow. *)
let%fox factors (prefix : (Value.t[@shape [ series; time ]]))
  : (Value.t[@shape [ series; time; time ]])
  =
  let series = (Value.dims prefix).:(0) in
  let time = (Value.dims prefix).:(1) in
  let dims = [: series; time; time :] in
  let row = Value.reshape prefix ~dims:[: series; time; 1 :] |> Value.broadcast ~dims in
  let causal =
    Tensor.init Bool ~dims:[: time; time :] ~f:(fun ix -> ix.:(0) >= ix.:(1))
    |> Value.of_tensor
    |> Value.broadcast ~dims
  in
  Value.select
    ~mask:causal
    ~on_true:(Value.sub row (Value.transpose row))
    ~on_false:(Value.broadcast (Value.scalar_like prefix Float.neg_infinity) ~dims)
  |> Value.exp
;;

let%fox scan
  ~(mixed : (bool[@static]))
  ~(block : (int[@static]))
  ~(log_decay : (Value.t[@shape [ batch; heads; time ]]))
  ~(write : (Value.t[@shape [ batch; time; state ]]))
  ~(read : (Value.t[@shape [ batch; time; state ]]))
  (x : (Value.t[@shape [ batch; heads; time; depth ]]))
  : (Value.t[@shape [ batch; heads; time; depth ]])
  =
  let dims = Value.dims x in
  let batch = dims.:(0) in
  let heads = dims.:(1) in
  let time = dims.:(2) in
  let depth = dims.:(3) in
  let state = (Value.dims write).:(2) in
  if time < 1 || block < 1 then invalid_arg "SSD needs positive block and time sizes";
  let block = Int.min time block in
  let blocks = Int.round_up ~to_multiple_of:block time / block in
  let padded = blocks * block in
  let pad x ~dim =
    if time = padded
    then x
    else (
      let padding =
        Iarray.mapi (Value.dims x) ~f:(fun i _ ->
          ~before:0, ~after:(if i = dim then padded - time else 0))
      in
      Value.pad x ~padding)
  in
  let matmul = Value.matmul ~precision:`Highest in
  (* In mixed mode, keep the decay factors, each block's accumulated writes and the
     recurrence across blocks in Float32. Round inputs to the local products and their
     gradients to Bfloat16. *)
  let project ~lhs ~rhs =
    match mixed with
    | false -> matmul lhs rhs
    | true ->
      matmul (Value.cast lhs Bfloat16) (Value.cast rhs Bfloat16)
      |> fun p -> Value.cast p Float32
  in
  let accumulate ~lhs ~rhs =
    match mixed with
    | false -> matmul lhs rhs
    | true ->
      Value.matmul
        ~precision:`Highest
        ~out_type:(T Float32)
        (Value.cast lhs Bfloat16)
        (Value.cast rhs Bfloat16)
  in
  let vectors x =
    pad x ~dim:1 |> Value.reshape ~dims:[: batch; 1; blocks; block; state :]
  in
  let write_t = Value.transpose (vectors write) in
  let read = vectors read in
  let x = pad x ~dim:2 |> Value.reshape ~dims:[: batch; heads; blocks; block; depth :] in
  let prefix =
    pad log_decay ~dim:2
    |> Value.reshape ~dims:[: batch * heads * blocks; block :]
    |> Value.cumsum ~dim:1
  in
  (* Contributions from this block, evaluated as causal attention. *)
  let local =
    let weights =
      (factors [@fox]) prefix
      |> Value.reshape ~dims:[: batch; heads; blocks; block; block :]
    in
    let scores =
      accumulate ~lhs:read ~rhs:write_t |> Value.broadcast ~dims:(Value.dims weights)
    in
    project ~lhs:(Value.mul scores weights) ~rhs:x
  in
  let output =
    if blocks = 1
    then local
    else (
      let scale v =
        Value.exp v
        |> Value.reshape ~dims:[: batch; heads; blocks; block; 1 :]
        |> Value.broadcast ~dims:(Value.dims x)
      in
      let last = Value.slice prefix ~dim:1 ~start:(block - 1) ~stop:block in
      (* Each block's own writes, decayed to the end of that block. *)
      let writes =
        let remaining =
          Value.sub (Value.broadcast last ~dims:(Value.dims prefix)) prefix
        in
        accumulate ~lhs:write_t ~rhs:(Value.mul (scale remaining) x)
        |> Value.reshape ~dims:[: batch * heads; blocks; state * depth :]
      in
      (* Run the same recurrence at block granularity and shift by one to obtain the state
         entering each block. *)
      let incoming =
        let zero = ~before:0, ~after:0 in
        let weights =
          Value.reshape last ~dims:[: batch * heads; blocks :]
          |> Value.cumsum ~dim:1
          |> (factors [@fox])
        in
        matmul weights writes
        |> Value.slice ~dim:1 ~start:0 ~stop:(blocks - 1)
        |> Value.pad ~padding:[: zero; ~before:1, ~after:0; zero :]
        |> Value.reshape ~dims:[: batch; heads; blocks; state; depth :]
      in
      Value.add local (Value.mul (scale prefix) (project ~lhs:read ~rhs:incoming)))
  in
  Value.reshape output ~dims:[: batch; heads; padded; depth :]
  |> Value.slice ~dim:2 ~start:0 ~stop:time
;;
