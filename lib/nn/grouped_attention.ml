open! Core
open! Fox
module A = Openxla.Op.Cudnn_attention

module Config = struct
  type t =
    { window : int option
    ; slots_per_row : int option
    }
  [@@deriving compare, hash, sexp_of]
end

module Gradient = struct
  type t =
    { config : Config.t
    ; wrt : [ `Query | `Key | `Value ]
    }
  [@@deriving compare, hash, sexp_of]
end

(* Operands are Q, K, V, the optional document starts, and a final cotangent on backward
   calls. A document capacity is static, the starts can vary between batches. *)
let infer ({ window; slots_per_row } : Config.t) ~wrt (operands : Shape.t iarray) =
  let invalid reason =
    Or_error.error_s [%message (reason : string) (operands : Shape.t iarray)]
  in
  let n = if Option.is_some slots_per_row then 4 else 3 in
  if Iarray.length operands <> n + Bool.to_int (Option.is_some wrt)
  then invalid "Wrong number of grouped attention operands"
  else (
    let query = operands.:(0) in
    let key = operands.:(1) in
    let value = operands.:(2) in
    match query.dims, key.dims with
    | [: batch; time; heads; depth :], [: rows; steps; kv_heads; width :]
      when Type.Packed.equal query.type_ (T Bfloat16)
           && batch = rows
           && batch > 0
           && time = steps
           && time > 0
           && width = depth
           && depth > 0
           && depth <= 128
           && depth % 8 = 0
           && heads > 0
           && kv_heads > 0
           && heads % kv_heads = 0
           && Type.Packed.equal query.type_ key.type_
           && Shape.equal key value ->
      let open Or_error.Let_syntax in
      let%bind () =
        match window with
        | Some n when n <= 0 -> invalid "The window must be positive"
        | None | Some _ -> Ok ()
      in
      let%bind () =
        match slots_per_row with
        | None -> Ok ()
        | Some slots_per_row ->
          if not (Shape.equal operands.:(3) { dims = [: batch; time :]; type_ = T Bool })
          then invalid "document_starts must be Boolean [batch, time]"
          else if slots_per_row < 2 || slots_per_row > time
          then invalid "slots_per_row must be between two and time"
          else if batch > 0x7fff_ffff / time / heads / depth
          then invalid "Element offsets must fit in S32"
          else Ok ()
      in
      (match wrt with
       | None -> Ok query
       | Some wrt ->
         if time < 2
         then invalid "Use portable attention for a one-step derivative"
         else if not (Shape.equal operands.:(n) query)
         then invalid "The cotangent must match the grouped attention output"
         else (
           match wrt with
           | `Query -> Ok query
           | `Key -> Ok key
           | `Value -> Ok value))
    | _ ->
      invalid
        "Expected nonempty Bfloat16 [batch, time, heads, depth], matching K and V, a \
         multiple of the KV heads and a depth divisible by eight up to 128")
;;

let requires_cuda () = invalid_arg "Fox.fused_grouped_attention: requires a CUDA jit"

let lower ({ window; slots_per_row } : Config.t) (context : Fox_jit.Primitive.context) =
  match context.target with
  | `Cpu | `Plugin _ -> requires_cuda ()
  | `Cuda _ ->
    let operands = context.operands in
    let segments =
      Option.map slots_per_row ~f:(fun slots_per_row ->
        let segments = A.Segments.create ~slots_per_row operands.:(3) in
        if slots_per_row < context.shape.dims.:(1)
        then context.check_capacity ~overflow:(A.Segments.overflow segments);
        segments)
    in
    A.Separate.forward
      ?segments
      ?window
      ~query:operands.:(0)
      ~key:operands.:(1)
      ~value:operands.:(2)
      ()
;;

let lower_gradient ({ config; wrt } : Gradient.t) context =
  let state = lower config context in
  let cotangent = Iarray.last_exn context.operands in
  let ~query, ~key, ~value = A.Separate.backward state ~cotangent in
  match wrt with
  | `Query -> query
  | `Key -> key
  | `Value -> value
;;

let pullback =
  Primitive.declare
    ~name:"Fox_nn.grouped_attention_pullback"
    ~cost:`Product
    (module Gradient)
    ~infer:(fun { config; wrt } -> infer config ~wrt:(Some wrt))
    [: Implements (Primitive.eager, fun _ _ -> requires_cuda ())
     ; Implements (Fox_jit.Primitive.backend, lower_gradient)
    :]
;;

(* All live directions reference one cuDNN call with the same Q, K, V, optional mask and
   cotangent. XLA shares the statistics and backward call between them. *)
let vjp (config : Config.t) ~operands ~active ~cotangent =
  let operands = Iarray.append operands [: cotangent :] in
  let gradient ~wrt ~active =
    if active
    then Some (Primitive.call pullback ~static:{ config; wrt } ~operands)
    else None
  in
  let query = gradient ~wrt:`Query ~active:active.:(0) in
  let key = gradient ~wrt:`Key ~active:active.:(1) in
  let value = gradient ~wrt:`Value ~active:active.:(2) in
  match config.slots_per_row with
  | None -> [: query; key; value :]
  | Some _ -> [: query; key; value; None :]
;;

let forward =
  Primitive.declare
    ~name:"Fox_nn.fused_grouped_attention"
    ~cost:`Shared_product
    (module Config)
    ~infer:(fun config -> infer config ~wrt:None)
    [: Implements (Primitive.eager, fun _ _ -> requires_cuda ())
     ; Implements
         ( Fox_jit.Primitive.backend
         , fun config context -> A.Separate.output (lower config context) )
     ; Primitive.vjp vjp
    :]
;;

let apply ~window ~documents ~query ~key ~value =
  let ~slots_per_row, ~operands =
    match documents with
    | None -> ~slots_per_row:None, ~operands:[: query; key; value :]
    | Some (~starts, ~slots_per_row) ->
      ~slots_per_row:(Some slots_per_row), ~operands:[: query; key; value; starts :]
  in
  Primitive.call forward ~static:{ window; slots_per_row } ~operands
;;

let describe primitive =
  match Primitive.matches forward primitive with
  | Some _ -> Some `Forward
  | None ->
    Option.map (Primitive.matches pullback primitive) ~f:(fun { config = _; wrt } ->
      `Backward wrt)
;;
