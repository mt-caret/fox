open! Core

module Dual_number = struct
  type t =
    { primal : Value.t
    ; tangent : Value.t option
    ; id : Id.t
    }
  [@@deriving sexp_of, fields ~getters]

  let type_id = Type_equal.Id.create ~name:"Dual_number" [%sexp_of: t]
  let to_value t : Value.t = Value.create ~value:t ~type_id ~shape:(Value.shape t.primal)
end

type t = { id : Id.t }

let create () = { id = Id.create () }
let zero_tangent shape = Tensor.zeros_of_shape shape |> Value.of_tensor

let dual_number t ~primal ~tangent : Dual_number.t =
  Option.iter tangent ~f:(fun tangent ->
    match Value.type_ primal with
    | T Float | T Float32 | T Bfloat16 ->
      [%test_eq: Shape.t] (Value.shape primal) (Value.shape tangent)
    | T Bool | T Int64 -> invalid_arg "Fox.jvp: only float inputs have tangents");
  { primal; tangent; id = t.id }
;;

let lift_value t ~operand value : Dual_number.t =
  let zeros () =
    (* Build zeros for captured arrays from a scalar. An operand already requires an
       operation handler, but a function returning a bare device constant can run without
       one. *)
    let dims = Value.dims value in
    let can_broadcast =
      Option.is_some (Value.coerce value ~type_id:Expr.Var.type_id)
      || (operand && Value.Private.is_device value)
    in
    if can_broadcast && not (Iarray.mem dims 0 ~equal:Int.equal)
    then Value.broadcast (Value.scalar_like value 0.) ~dims
    else zero_tangent (Value.shape value)
  in
  match Value.coerce value ~type_id:Dual_number.type_id with
  | Some x when Id.equal t.id x.id -> x
  | Some _ | None ->
    (match Value.type_ value with
     | T Float | T Float32 | T Bfloat16 ->
       dual_number t ~primal:value ~tangent:(Some (zeros ()))
     | T Bool | T Int64 -> dual_number t ~primal:value ~tangent:None)
;;

let lift t = lift_value t ~operand:false

(* Empty outputs have a constant tangent. Skip building the masks and weights. *)
let masked_tangent a b ~f =
  Option.map2 a b ~f:(fun da db ->
    let dims = Value.dims da in
    if Iarray.mem dims 0 ~equal:Int.equal then zero_tangent (Value.shape da) else f da db)
;;

let unary_tangent kind ~input ~primal tangent =
  let dims = Value.dims input in
  if Iarray.mem dims 0 ~equal:Int.equal
  then zero_tangent (Value.shape primal)
  else (
    match kind with
    | Op.Unary.Neg -> Value.neg tangent
    | Round_e4m3fn -> Value.broadcast (Value.scalar_like input 0.) ~dims
    | Sin -> Value.O.(Value.cos input * tangent)
    | Cos -> Value.O.(-Value.sin input * tangent)
    | Sqrt -> Value.div tangent (Value.scale primal 2.)
    | Exp -> Value.mul primal tangent
    | Log -> Value.div tangent input
    | Tanh ->
      let one = Value.broadcast (Value.scalar_like primal 1.) ~dims in
      Value.O.((one - (primal * primal)) * tangent)
    | Erf ->
      let factor =
        Value.scale (Value.exp Value.O.(-(input * input))) (2. /. Float.sqrt Float.pi)
      in
      Value.mul factor tangent
    | Sigmoid ->
      let one = Value.broadcast (Value.scalar_like primal 1.) ~dims in
      Value.O.(primal * (one - primal) * tangent))
;;

let extremum_tangent ~input ~primal ~dims ~keep_dims tangent =
  let input_dims = Value.dims input in
  if Iarray.mem input_dims 0 ~equal:Int.equal
  then zero_tangent (Value.shape primal)
  else (
    let kept =
      match keep_dims with
      | true -> primal
      | false ->
        let shape =
          Op.infer_shape_exn (Sum { value = Value.shape input; dims; keep_dims = true })
        in
        Value.reshape primal ~dims:(Shape.dims shape)
    in
    (* Count ties over all reduced axes together. Sequential per-axis averages would give
       unequal weights when slices have different numbers of ties. *)
    let mask = Value.eq input (Value.broadcast kept ~dims:input_dims) in
    let fill x = Value.broadcast (Value.scalar_like input x) ~dims:input_dims in
    let zero = fill 0. in
    let selected on_true = Value.select ~mask ~on_true ~on_false:zero in
    (* Divide before summing so large finite tied tangents need not overflow. *)
    let count =
      selected (fill 1.)
      |> Value.sum ~dims ~keep_dims:true
      |> Value.broadcast ~dims:input_dims
    in
    Value.div (selected tangent) count |> Value.sum ~dims ~keep_dims)
;;

let division_tangent ~a ~b ~quotient da db =
  (* Reuse [a / b] so that the terms cancel exactly for [x / x]. If it overflowed, scale
     [db] first to avoid infinity times zero. Select the coefficients before multiplying
     by the tangent so the transpose sees the same linear map. *)
  let fill x = Value.broadcast (Value.scalar_like a x) ~dims:(Value.dims a) in
  let finite =
    Value.lt (Value.maximum quotient (Value.neg quotient)) (fill Float.infinity)
  in
  let numerator = Value.select ~mask:finite ~on_true:quotient ~on_false:a in
  let denominator = Value.select ~mask:finite ~on_true:(fill 1.) ~on_false:b in
  Value.O.((da - (numerator * (db / denominator))) / b)
;;

let handle t ~f =
  let custom ({ primal; tangent } : Fox_effect.Private.Unary_rule.t) x =
    let x = lift_value t ~operand:true x in
    let primal = primal x.primal in
    let tangent = Option.map x.tangent ~f:(tangent ~input:x.primal ~primal) in
    Some (dual_number t ~primal ~tangent |> Dual_number.to_value)
  in
  Fox_effect.Private.handle_jvp ~f ~custom ~handle:(fun op ->
    (* Rotary tables are fixed model constants. A zero tangent constructed by [lift_value]
       for captured tables is safe to ignore. An active tangent is not. *)
    (match op with
     | Op.Fused_qkv { qkv = _; cos; sin; eps = _; query_scale = _; pass = _ } ->
       let active value =
         match Value.coerce value ~type_id:Dual_number.type_id with
         | Some x -> Id.equal t.id x.id
         | None -> false
       in
       if active cos || active sin
       then invalid_arg "Fox.fused_qkv: cannot differentiate rotary tables"
     | _ -> ());
    let op = Op.map op ~f:(lift_value t ~operand:true) in
    (* Evaluate the primal first. If the caller catches an error, [linearize] must not
       record a tangent equation that replays the failed operation. *)
    let primal = Op.map op ~f:Dual_number.primal |> Op.eval (module Value) in
    let tangent =
      match op with
      | Unary (kind, a) ->
        Option.map a.tangent ~f:(unary_tangent kind ~input:a.primal ~primal)
      | Cast (value, T type_) ->
        (match type_ with
         | Int64 | Bool -> None
         | Float | Float32 | Bfloat16 ->
           Some
             (match value.tangent with
              | Some tangent -> Value.cast tangent type_
              | None ->
                Value.broadcast (Value.scalar_like primal 0.) ~dims:(Value.dims primal)))
      | Axis_index -> None
      | Psum x -> Option.map x.tangent ~f:Value.Parallel.psum
      | Pmean x -> Option.map x.tangent ~f:Value.Parallel.pmean
      | All_gather { value; replicas = _ } ->
        Option.map value.tangent ~f:Value.Parallel.all_gather
      | Psum_scatter { value; replicas = _ } ->
        Option.map value.tangent ~f:Value.Parallel.psum_scatter
      | Fp8_pullback _ -> Operators_intf.Fp8.unsupported ()
      | Soft_cap { input; limit; part } ->
        Option.map input.tangent ~f:(fun dx ->
          let dx = Value.cast dx Float32 in
          let x = input.primal in
          match part with
          | `Value ->
            let weight = Value.For_backend.soft_cap x ~limit ~part:`Slope in
            Value.cast (Value.mul weight dx) Bfloat16
          | `Slope ->
            let x = Value.cast x Float32 in
            let bound =
              Value.scalar_like x limit |> Value.broadcast ~dims:(Value.dims x)
            in
            (* The slope is (c / hypot(c, x))^3. Divide both terms by their maximum before
               squaring so that large finite logits stay finite. *)
            let scale = Value.maximum bound (Value.maximum x (Value.neg x)) in
            let a = Value.div x scale in
            let b = Value.div bound scale in
            let denominator = Value.add (Value.mul a a) (Value.mul b b) in
            let factor = Value.div (Value.mul primal a) denominator in
            Value.mul dx (Value.scale (Value.div factor scale) (-3.)))
      | Online_log_softmax input ->
        Option.map input.tangent ~f:(fun dx ->
          let dx = Value.cast dx Float32 in
          let mean =
            Value.mul (Value.exp primal) dx
            |> Value.sum ~dims:(`Just [ -1 ]) ~keep_dims:true
            |> Value.broadcast ~dims:(Value.dims primal)
          in
          Value.sub dx mean)
      | Fused_qkv { qkv; cos; sin; eps; query_scale; pass = `Forward } ->
        Option.map qkv.tangent ~f:(fun dx ->
          Value.For_backend.fused_qkv
            qkv.primal
            ~cos:cos.primal
            ~sin:sin.primal
            ~eps
            ~query_scale
            ~pass:(`Tangent dx))
      | Fused_qkv _ ->
        invalid_arg "Fox.fused_qkv: use rms_norm and Rotary.apply for higher derivatives"
      | Fused_attention { qkv; seed; rate; window; pass = `Forward } ->
        (* The CUDA primitive only supplies a pullback. Preserve the linear map as an
           equation and let reverse mode transpose it before lowering. *)
        Option.map qkv.tangent ~f:(fun dx ->
          Value.For_backend.fused_attention
            qkv.primal
            ~seed:seed.primal
            ~rate
            ~window
            ~pass:(`Tangent dx))
      | Fused_attention _ ->
        invalid_arg "Fox.fused_attention: higher derivatives require unfused attention"
      | Fused_layer_norm { input; weight; eps; kind; pass = Forward } ->
        (* Keep both directions in one linear equation. Its transpose computes both
           gradients with a single CUDA kernel. *)
        Option.map2 input.tangent weight.tangent ~f:(fun dx dw ->
          Value.For_backend.fused_layer_norm
            input.primal
            ~kind
            ~weight:weight.primal
            ~eps
            ~pass:(Tangent { input = dx; weight = dw }))
      | Fused_layer_norm { kind; input = _; weight = _; eps = _; pass = _ } ->
        let name = Operators_intf.Layer_norm.name kind in
        invalid_arg [%string "Fox.fused_%{name}: use %{name} for higher derivatives"]
      | Random_bits _ | Argsort _ | Argmax _ -> None
      | Take_along_axis { value; dim; indices } ->
        Option.map value.tangent ~f:(Value.take_along_axis ~dim ~indices:indices.primal)
      | Scatter_add_along_axis { value; dim; indices; size } ->
        Option.map
          value.tangent
          ~f:(Value.scatter_add_along_axis ~dim ~indices:indices.primal ~size)
      | Binary (Add, a, b) -> Option.map2 a.tangent b.tangent ~f:Value.add
      | Binary (Sub, a, b) -> Option.map2 a.tangent b.tangent ~f:Value.sub
      | Binary (Mul, a, b) ->
        Option.map2 a.tangent b.tangent ~f:(fun da db ->
          Value.O.((da * b.primal) + (a.primal * db)))
      | Binary (Div, a, b) ->
        Option.map2
          a.tangent
          b.tangent
          ~f:(division_tangent ~a:a.primal ~b:b.primal ~quotient:primal)
      | Binary ((Maximum | Minimum), a, b) ->
        masked_tangent a.tangent b.tangent ~f:(fun da db ->
          Value.select
            ~mask:(Value.eq a.primal b.primal)
            ~on_true:(Value.add (Value.scale da 0.5) (Value.scale db 0.5))
            ~on_false:
              (Value.select ~mask:(Value.eq primal a.primal) ~on_true:da ~on_false:db))
      | Binary ((Eq | Gt | Lt), _, _) -> None
      | Select { mask; on_true; on_false } ->
        masked_tangent on_true.tangent on_false.tangent ~f:(fun on_true on_false ->
          Value.select ~mask:mask.primal ~on_true ~on_false)
      | Matmul { lhs; rhs; precision; out_type } ->
        (* For wide results, use Float32 products in the linearization. Transposition then
           keeps upstream cotangents in Float32 through the dot and rounds each input
           gradient back to its operand type. *)
        let operand x =
          match out_type, Value.type_ lhs.primal with
          | Some (T Float32), T Bfloat16 -> Value.cast x Float32
          | _ -> x
        in
        Option.map2 lhs.tangent rhs.tangent ~f:(fun da db ->
          Value.add
            (Value.matmul ~precision (operand da) (operand rhs.primal))
            (Value.matmul ~precision (operand lhs.primal) (operand db)))
      | Transpose a -> Option.map a.tangent ~f:Value.transpose
      | Permute { value; axes } -> Option.map value.tangent ~f:(Value.permute ~axes)
      | Sum { value; dims; keep_dims } ->
        Option.map value.tangent ~f:(Value.sum ~dims ~keep_dims)
      | Max { value; dims; keep_dims } | Min { value; dims; keep_dims } ->
        Option.map
          value.tangent
          ~f:(extremum_tangent ~input:value.primal ~primal ~dims ~keep_dims)
      | Broadcast { value; dims } -> Option.map value.tangent ~f:(Value.broadcast ~dims)
      | Reshape { value; dims } -> Option.map value.tangent ~f:(Value.reshape ~dims)
      | Slice { value; dim; start; stop } ->
        Option.map value.tangent ~f:(Value.slice ~dim ~start ~stop)
      | Concat { values; dim } ->
        Nonempty_list.map values ~f:Dual_number.tangent
        |> Nonempty_list.option_all
        |> Option.map ~f:(Value.concat ~dim)
      | Gather { value; dim; indices } ->
        Option.map value.tangent ~f:(Value.gather ~dim ~indices:indices.primal)
      | Index_add { base; dim; indices; updates } ->
        (match base.tangent, updates.tangent with
         | dx, None -> dx
         | None, Some du ->
           let size = (Value.dims base.primal).:(dim) in
           Some (Value.scatter_add du ~dim ~indices:indices.primal ~size)
         | Some dx, Some du ->
           Some (Value.index_add dx ~dim ~indices:indices.primal ~updates:du))
      | Scatter_add { value; dim; indices; size } ->
        Option.map value.tangent ~f:(Value.scatter_add ~dim ~indices:indices.primal ~size)
    in
    dual_number t ~primal ~tangent |> Dual_number.to_value)
;;
