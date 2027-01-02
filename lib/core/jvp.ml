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

type t =
  { id : Id.t
  ; mode : [ `Forward | `Reverse of regions | `Linearize of regions ]
  }

and regions =
  { scan : t -> Control_flow.Scan.t -> Control_flow.Scan.result
  ; cond : t -> Control_flow.Cond.t -> Value.t list
  }

let create ~mode = { id = Id.create (); mode }
let zero_tangent shape = Tensor.zeros_of_shape shape |> Value.of_tensor

let broadcast_zero ({ Shape.dims; type_ } as shape) =
  if Iarray.is_empty dims || Iarray.mem dims 0 ~equal:Int.equal
  then zero_tangent shape
  else Value.broadcast (zero_tangent { dims = [::]; type_ }) ~dims
;;

let current_dual t value =
  match Value.coerce value ~type_id:Dual_number.type_id with
  | Some x when Id.equal t.id x.id -> Some x
  | Some _ | None -> None
;;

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
    (* A frozen array can be wrapped by an outer trace. Build its tangent from a scalar
       whenever we have an operation handler. A function returning a bare constant may run
       without one. *)
    if operand || Staging.is_active ()
    then broadcast_zero (Value.shape value)
    else zero_tangent (Value.shape value)
  in
  match current_dual t value with
  | Some x -> x
  | None ->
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
    | Round_e4m3fn | Round_e5m2 -> Value.broadcast (Value.scalar_like input 0.) ~dims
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

let pullback ~input ~tangents ~forward ~backward =
  let ~value, ~residuals = forward input in
  let outputs = Value_tree.to_def value in
  let inputs = Value_tree.to_def input in
  let saved = Value_tree.to_def residuals in
  let apply ~residuals cotangents =
    let result =
      backward
        ~residuals:(Value_tree.unflatten residuals ~def:saved)
        ~cotangents:(Value_tree.unflatten cotangents ~def:outputs)
    in
    if not ([%compare.equal: Value_tree.Def.t] inputs (Value_tree.to_def result))
    then
      invalid_arg "Fox.custom_vjp: cotangents must match the input tree, shapes and types";
    Value_tree.flatten result
  in
  let shapes = Value_tree.Def.flatten outputs in
  List.iter shapes ~f:(fun shape ->
    match Shape.type_ shape with
    | T (Float | Float32 | Bfloat16) -> ()
    | T (Int64 | Bool) ->
      invalid_arg "Fox.custom_vjp: only floating-point outputs have cotangents");
  let tangent =
    match shapes with
    | [] -> []
    | shape :: shapes ->
      Partial_eval.record_call
        ~tangents:(Value_tree.flatten tangents)
        ~residuals:(Value_tree.flatten residuals)
        ~output_shapes:(Nonempty_list.create shape shapes)
        ~apply
  in
  ~value, ~tangent:(Value_tree.unflatten tangent ~def:outputs)
;;

let apply_rule t ({ primal; derivative } : Fox_effect.Private.Rule.t) ~input ~tangents =
  let apply () =
    match derivative with
    | Jvp tangent ->
      let primal = primal input in
      let tangent = tangent ~input ~primal ~tangent:tangents in
      if not
           ([%compare.equal: Value_tree.Def.t]
              (Value_tree.to_def primal)
              (Value_tree.to_def tangent))
      then
        invalid_arg "Fox.custom_jvp: tangent must match the output tree, shapes and types";
      ~value:primal, ~tangent
    | Vjp { forward; backward } ->
      (match t.mode with
       | `Forward | `Linearize _ ->
         invalid_arg "Fox.custom_vjp: forward mode requires a custom JVP"
       | `Reverse _ -> pullback ~input ~tangents ~forward ~backward)
  in
  let ~value:primal, ~tangent =
    match t.mode with
    | `Forward -> apply ()
    | `Linearize _ | `Reverse _ -> Partial_eval.with_primal_control ~f:apply
  in
  let outputs =
    List.map2_exn
      (Value_tree.flatten primal)
      (Value_tree.flatten tangent)
      ~f:(fun primal tangent ->
        dual_number t ~primal ~tangent:(Some tangent) |> Dual_number.to_value)
  in
  Some (Value_tree.unflatten outputs ~def:(Value_tree.to_def primal))
;;

(* Lift would supply zeros even for constants and outer duals. Strip only this trace's
   wrappers and keep absent directions distinct from explicit zeros. *)
let directions t values =
  List.map values ~f:(fun value ->
    match current_dual t value with
    | None -> value, None
    | Some dual -> dual.primal, dual.tangent)
  |> List.unzip
;;

let rule t (rule : Fox_effect.Private.Rule.t) inputs =
  let primals, tangents = directions t (Value_tree.flatten inputs) in
  let def = Value_tree.to_def inputs in
  let input = Value_tree.unflatten primals ~def in
  if List.for_all tangents ~f:Option.is_none
  then Some (rule.primal input)
  else (
    let tangents =
      List.map2_exn primals tangents ~f:(fun x dx ->
        Option.value_or_thunk dx ~default:(fun () ->
          (* A custom rule may only forward its arguments. Outside staging it can run
             without any handler for [Value.broadcast]. *)
          let shape = Value.shape x in
          if Staging.is_active () then broadcast_zero shape else zero_tangent shape))
      |> Value_tree.unflatten ~def
    in
    apply_rule t rule ~input ~tangents)
;;

(* [linearize] and reverse mode give each differentiated input an unknown direction. If
   all directions are known, the linear map is zero, even for a captured tensor
   transformed inside the function. For primitives with only a pullback, emitting a
   tangent in this case would put an unsupported operation in the primal graph. *)
let reverse_only_tangent t ~primal ~directions ~f =
  match t.mode with
  | `Forward -> f ()
  | `Linearize _ | `Reverse _ ->
    let scope = Partial_eval.current () in
    if List.for_all directions ~f:(Partial_eval.is_known scope)
    then broadcast_zero (Value.shape primal)
    else f ()
;;

(* A custom derivative sees an absent direction for a captured operand. In particular, do
   not allocate a full-sized zero for an inactive weight or a discrete key. *)
let lift_op t (op : Value.t Op.t) : Dual_number.t Op.t =
  let lift () = Op.map op ~f:(lift_value t ~operand:true) in
  match op with
  | Custom { primitive; operands } ->
    let operands =
      Iarray.map operands ~f:(fun value ->
        match current_dual t value with
        | Some dual -> dual
        | None -> dual_number t ~primal:value ~tangent:None)
    in
    Custom { primitive; operands }
  | Fused_qkv { qkv = _; cos; sin; eps = _; query_scale = _; pass = _ } ->
    let active value = Option.is_some (current_dual t value) in
    if active cos || active sin
    then invalid_arg "Fox.fused_qkv: cannot differentiate rotary tables";
    lift ()
  | Unary _
  | Binary _
  | Cast _
  | Axis_index
  | Group_index _
  | Grouped _
  | Psum _
  | Pmean _
  | All_gather _
  | Psum_scatter _
  | Fp8_pullback _
  | Soft_cap _
  | Online_log_softmax _
  | Ragged_dot _
  | Quartet_linear _
  | Fused_attention _
  | Fused_grouped_attention _
  | Fused_layer_norm _
  | Random_bits _
  | Argsort _
  | Argmax _
  | Take_along_axis _
  | Scatter_add_along_axis _
  | Select _
  | Matmul _
  | Transpose _
  | Permute _
  | Sum _
  | Max _
  | Min _
  | Broadcast _
  | Reshape _
  | Slice _
  | Update_slice _
  | Concat _
  | Gather _
  | Index_add _
  | Scatter_add _ -> lift ()
;;

let primitive_tangent t primitive ~operands ~primal =
  match Value.type_ primal with
  | T (Bool | Int64) -> None
  | T (Float | Float32 | Bfloat16) ->
    let directions = Iarray.map operands ~f:Dual_number.tangent in
    (* Reverse mode and linearization can prove an operand is frozen even when its primal
       was computed by an operation inside this transformation. *)
    let tangents =
      match t.mode with
      | `Forward -> directions
      | `Reverse _ | `Linearize _ ->
        let scope = Partial_eval.current () in
        Iarray.map
          directions
          ~f:(Option.filter ~f:(fun d -> not (Partial_eval.is_known scope d)))
    in
    let operands = Iarray.map operands ~f:Dual_number.primal in
    let shape = Value.shape primal in
    let tangent () =
      if Iarray.for_all tangents ~f:Option.is_none
      then broadcast_zero shape
      else (
        let vjp = Primitive.find primitive ~backend:Derivatives.primitive_vjp in
        match t.mode, vjp with
        | `Reverse _, Some rule ->
          let active = Iarray.map tangents ~f:Option.is_some in
          (* The recorded call contains only active directions, in operand order. *)
          let accumulate_into =
            Option.bind rule.accumulate_into ~f:(fun index ->
              if index < 0 || index >= Iarray.length active
              then
                raise_s
                  [%message
                    "Invalid primitive accumulation operand"
                      (primitive : Primitive.t)
                      (index : int)];
              if active.:(index)
              then Some (Iarray.count (Iarray.subo active ~len:index) ~f:Fn.id)
              else None)
          in
          (* Capture only the activity mask. The operands themselves must pass through the
             checkpoint's residual policy, including inside scans. *)
          let apply ~residuals ~accumulated cotangents =
            Derivatives.pullback
              primitive
              ~rule
              ~accumulated
              ~active
              ~operands:(Iarray.of_list residuals)
              ~cotangent:(List.hd_exn cotangents)
          in
          Partial_eval.record_primitive
            ~accumulate_into
            ~primitive
            ~operands
            ~tangents:(Iarray.to_list tangents |> List.filter_opt)
            ~shape
            ~apply
        | (`Linearize _ | `Forward), (Some _ | None) | `Reverse _, None ->
          Derivatives.pushforward
            primitive
            ~operands
            ~primal
            ~tangents
            ~transpose:(Option.is_none vjp))
    in
    Some
      (match t.mode with
       | `Forward -> tangent ()
       | `Reverse _ | `Linearize _ -> Partial_eval.with_primal_control ~f:tangent)
;;

let handle_ops t ~regions ~f =
  let custom ({ primal; tangent } : Fox_effect.Private.Unary_rule.t) x =
    match current_dual t x with
    | None -> Some (primal x)
    | Some x ->
      let primal = primal x.primal in
      (match tangent with
       | Stop -> Some primal
       | Pushforward push ->
         let tangent = Option.map x.tangent ~f:(push ~input:x.primal ~primal) in
         Some (dual_number t ~primal ~tangent |> Dual_number.to_value))
  in
  let differentiate op ~primal =
    let op = lift_op t op in
    let tangent =
      match op with
      | Custom { primitive; operands } -> primitive_tangent t primitive ~operands ~primal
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
      | Axis_index | Group_index _ -> None
      | Grouped { operation; axis; value } ->
        Option.map value.tangent ~f:(fun value ->
          Op.eval (module Value) (Grouped { operation; axis; value }))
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
      | Quartet_linear { input; weight; key; pass = Forward } ->
        (* Preserve the two directions until the reverse pass can request the stochastic
           pullback. The estimator is not a forward derivative. *)
        Option.map2 input.tangent weight.tangent ~f:(fun dx dw ->
          reverse_only_tangent t ~primal ~directions:[ dx; dw ] ~f:(fun () ->
            Value.For_backend.quartet_linear
              ~key:key.primal
              ~weight:weight.primal
              ~pass:(Tangent { input = dx; weight = dw })
              input.primal))
      | Quartet_linear _ ->
        invalid_arg "Fox.quartet_linear: higher derivatives are unavailable"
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
        Option.map qkv.tangent ~f:(fun dx ->
          reverse_only_tangent t ~primal ~directions:[ dx ] ~f:(fun () ->
            Value.For_backend.fused_attention
              qkv.primal
              ~seed:seed.primal
              ~rate
              ~window
              ~pass:(`Tangent dx)))
      | Fused_attention _ ->
        invalid_arg "Fox.fused_attention: higher derivatives require unfused attention"
      | Fused_grouped_attention
          ({ inputs = { query; key; value }; pass = Forward; documents = _; window = _ }
           as op) ->
        let open Option.Let_syntax in
        let%map query = query.tangent
        and key = key.tangent
        and value = value.tangent in
        reverse_only_tangent t ~primal ~directions:[ query; key; value ] ~f:(fun () ->
          let op = Grouped_attention.map op ~f:Dual_number.primal in
          Value.For_backend.fused_grouped_attention
            { op with pass = Tangent { query; key; value } })
      | Fused_grouped_attention _ ->
        invalid_arg
          "Fox.fused_grouped_attention: use unfused attention for higher derivatives"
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
      | Ragged_dot { lhs; rhs; ids; groups; mode } ->
        let dot = Value.For_backend.ragged_dot ~ids:ids.primal ~groups ~mode in
        Option.map2 lhs.tangent rhs.tangent ~f:(fun dx dw ->
          Value.add (dot ~lhs:dx ~rhs:rhs.primal) (dot ~lhs:lhs.primal ~rhs:dw))
      | Select { mask; on_true; on_false } ->
        masked_tangent on_true.tangent on_false.tangent ~f:(fun on_true on_false ->
          Value.select ~mask:mask.primal ~on_true ~on_false)
      | Matmul { lhs; rhs; precision; out_type } ->
        (* For wide results, use Float32 products in the linearization. Transposition then
           keeps upstream cotangents in Float32 through the dot and rounds each input
           gradient back to its operand type. *)
        let operand =
          match
            Type.Packed.matmul_result_exn ~input:(Value.type_ lhs.primal) ~out_type
          with
          | `Bfloat16_to_float32 -> fun x -> Value.cast x Float32
          | `Native | `Bfloat16 -> Fn.id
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
      | Update_slice { base; dim; start; update } ->
        Option.map2 base.tangent update.tangent ~f:(fun base update ->
          Value.update_slice base ~dim ~start:start.primal ~update)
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
    dual_number t ~primal ~tangent |> Dual_number.to_value
  in
  let handle op =
    (* Keep a frozen subgraph outside this trace. Manufacturing a zero tangent here would
       make a later primitive request a derivative for a constant. A zero supplied by the
       caller is still an active direction. Leave outer duals intact. *)
    let active = ref false in
    let strip value =
      match current_dual t value with
      | None -> value
      | Some dual ->
        if Option.is_some dual.tangent then active := true;
        dual.primal
    in
    (* Evaluate the primal first. If the caller catches an error, [linearize] must not
       record a tangent equation that replays the failed operation. *)
    let primal = Op.map op ~f:strip |> Op.eval (module Value) in
    if !active then differentiate op ~primal else primal
  in
  Fox_effect.Private.handle_jvp_with regions ~f ~rule:(rule t) ~custom ~handle
;;

(* Every floating carry gets a tangent, even a constant initial carry. A later iteration
   may make it depend on a differentiable input or shared weight. *)
let pack t values =
  let duals = List.map values ~f:(lift_value t ~operand:true) in
  List.map duals ~f:Dual_number.primal @ List.filter_map duals ~f:Dual_number.tangent
;;

let differentiable x =
  match Value.type_ x with
  | T Float | T Float32 | T Bfloat16 -> true
  | T Int64 | T Bool -> false
;;

let split_inputs t values =
  let primals, directions = directions t values in
  let active = List.map directions ~f:Option.is_some in
  ~primals, ~tangents:(List.filter_opt directions), ~active
;;

let activity t values =
  List.map values ~f:(fun value ->
    Option.is_some (Option.bind (current_dual t value) ~f:Dual_number.tangent))
;;

(* Initial and final carries can differ in activity. While tracing a step, any floating
   carry may be active from an earlier iteration. An empty scan returns exactly its
   initial carry and fresh empty stacks, independent of what the body would compute. *)
let scan_activity t ~steps ~init ~outputs =
  if steps = 0
  then ~carry:(activity t init), ~outputs:(List.map outputs ~f:(Fn.const false))
  else ~carry:(List.map init ~f:differentiable), ~outputs
;;

let unpack t ~slots ~active values =
  let #(primals, tangents) = List.split_n values (List.length active) in
  let tangents, duals =
    List.fold_map
      (List.zip_exn primals active)
      ~init:tangents
      ~f:(fun tangents (primal, active) ->
        if active
        then (
          let tangent = Some (List.hd_exn tangents) in
          List.tl_exn tangents, Dual_number.to_value (dual_number t ~primal ~tangent))
        else (
          (* Result slots have a common layout across branches. Consume a zero placeholder
             without turning it into an active direction. *)
          let rest =
            match slots with
            | `Results when differentiable primal -> List.tl_exn tangents
            | `Inputs | `Results -> tangents
          in
          rest, primal))
  in
  assert (List.is_empty tangents);
  duals
;;

let unpack_inputs t = unpack t ~slots:`Inputs
let unpack_results t = unpack t ~slots:`Results

let rec handle : type a. t -> f:(unit -> a) -> a =
  fun t ~f ->
  let { scan; cond } =
    match t.mode with
    | `Forward -> { scan; cond }
    | `Linearize regions | `Reverse regions -> regions
  in
  (* The primitive and region handlers must leave scope together while interpreting a
     custom rule. Otherwise a scan inside its primal is differentiated a second time. *)
  let regions = Control_flow.handler ~scan:(scan t) ~cond:(cond t) in
  handle_ops t ~regions ~f

and cond t ({ predicate; inputs; on_true; on_false } : Control_flow.Cond.t) =
  let ~primals, ~tangents, ~active = split_inputs t inputs in
  let yes = Set_once.create () in
  let no = Set_once.create () in
  let branch outputs f values =
    let values = unpack_inputs t ~active values in
    let values = handle t ~f:(fun () -> f values) in
    Set_once.set_exn outputs ~here:[%here] (activity t values);
    pack t values
  in
  let results =
    Control_flow.cond
      { predicate = (lift t predicate).primal
      ; inputs = primals @ tangents
      ; on_true = branch yes on_true
      ; on_false = branch no on_false
      }
  in
  (* The predicate can change between calls to the same compiled program. *)
  let active = List.map2_exn (Set_once.get_exn yes) (Set_once.get_exn no) ~f:( || ) in
  unpack_results t ~active results

and scan t ({ steps; reverse; init; inputs; step } : Control_flow.Scan.t) =
  let ~primals, ~tangents, ~active = split_inputs t inputs in
  let carry_slots = List.map init ~f:differentiable in
  let output_activity = Set_once.create () in
  let step ~carry ~input =
    let carry = unpack_results t ~active:carry_slots carry in
    let input = unpack_inputs t ~active input in
    let ~carry, ~output = handle t ~f:(fun () -> step ~carry ~input) in
    Set_once.set_exn output_activity ~here:[%here] (activity t output);
    ~carry:(pack t carry), ~output:(pack t output)
  in
  let ~carry, ~outputs =
    Control_flow.scan
      { steps; reverse; init = pack t init; inputs = primals @ tangents; step }
  in
  let ~carry:carry_active, ~outputs:outputs_active =
    scan_activity t ~steps ~init ~outputs:(Set_once.get_exn output_activity)
  in
  ( ~carry:(unpack_results t ~active:carry_active carry)
  , ~outputs:(unpack_results t ~active:outputs_active outputs) )
;;
