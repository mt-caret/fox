open! Core
open! Fox
module A = Openxla.Op.Cudnn_attention

module Config = struct
  type t =
    { rate : float
    ; window : int option
    }
  [@@deriving compare, hash, sexp_of]
end

let infer ~backward ({ rate; window } : Config.t) (operands : Shape.t iarray) =
  let invalid message =
    Or_error.error_s [%message (message : string) (operands : Shape.t iarray)]
  in
  let expected = if backward then 3 else 2 in
  if Iarray.length operands <> expected
  then invalid "Expected packed QKV, a seed and a cotangent only for the backward pass"
  else (
    let qkv = operands.:(0) in
    let seed = operands.:(1) in
    match qkv.dims with
    | [: batch; time; 3; heads; depth :]
      when Type.Packed.equal qkv.type_ (T Bfloat16)
           && Shape.equal seed { dims = [::]; type_ = T Int64 }
           && batch > 0
           && time > 0
           && heads > 0
           && depth > 0
           && depth % 8 = 0 ->
      let output = { Shape.dims = [: batch; time; heads; depth :]; type_ = T Bfloat16 } in
      if Option.exists window ~f:(fun w -> w <= 0)
      then invalid "Expected a positive number of visible keys"
      else if not Float.(rate >= 0. && rate < 1.)
      then invalid "Expected a dropout rate in [0, 1)"
      else if not backward
      then Ok output
      else if time < 2
      then invalid "Use portable attention for a one-step derivative"
      else if not (Shape.equal operands.:(2) output)
      then invalid "The cotangent must match the packed attention output"
      else Ok qkv
    | _ ->
      invalid
        "Expected nonempty BF16 [batch, time, 3, heads, depth] with depth a multiple of \
         8 and a scalar Int64 key")
;;

let requires_cuda () = invalid_arg "Fox.fused_attention: requires a CUDA jit"

let lower ({ rate; window } : Config.t) (context : Fox_jit.Primitive.context) =
  match context.target with
  | `Cpu | `Plugin _ -> requires_cuda ()
  | `Cuda _ ->
    let qkv = context.operands.:(0) in
    let seed = context.operands.:(1) in
    let dropout = Option.some_if Float.(rate > 0.) (~rate, ~seed) in
    A.forward ?window ?dropout qkv
;;

let pullback =
  Primitive.declare
    ~name:"Fox_nn.packed_attention_pullback"
    ~cost:`Product
    (module Config)
    ~infer:(infer ~backward:true)
    [: Implements (Primitive.eager, fun _ _ -> requires_cuda ())
     ; Implements
         ( Fox_jit.Primitive.backend
         , fun config context ->
             A.backward (lower config context) ~cotangent:context.operands.:(2) )
    :]
;;

let is_packed_gradient primitive = Option.is_some (Primitive.matches pullback primitive)

let vjp static ~operands ~active ~cotangent =
  let gradient =
    if active.:(0)
    then
      Some
        (Primitive.call
           pullback
           ~static
           ~operands:(Iarray.append operands [: cotangent :]))
    else None
  in
  [: gradient; None :]
;;

(* XLA can share the forward call and its statistics with the pullback when the projection
   and dropout seed are the same operands in both calls. *)
let forward =
  Primitive.declare
    ~name:"Fox_nn.packed_attention"
    ~cost:`Shared_product
    (module Config)
    ~infer:(infer ~backward:false)
    [: Implements (Primitive.eager, fun _ _ -> requires_cuda ())
     ; Implements
         (Fox_jit.Primitive.backend, fun config context -> A.output (lower config context))
     ; Primitive.vjp vjp
    :]
;;

let packed ~seed ~rate ~window qkv =
  Primitive.call forward ~static:{ rate; window } ~operands:[: qkv; seed :]
;;

let describe primitive =
  match Primitive.matches forward primitive with
  | Some { rate = _; window } -> Some (~direction:`Forward, ~window)
  | None ->
    Option.map (Primitive.matches pullback primitive) ~f:(fun { rate = _; window } ->
      ~direction:`Backward, ~window)
;;
