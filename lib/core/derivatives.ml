open! Core

(* Each user callback sees only its own explicit arguments and concrete constants. Tagging
   these locally is important even in eager AD. Otherwise a captured dual can reach a
   different trace without passing through the custom derivative. *)
module Dependency = struct
  type t =
    | Constant
    | Zero
    | Linear

  let reject () =
    invalid_arg "Fox.custom_jvp: the tangent rule must be linear in its tangent argument"
  ;;

  let is_linear = function
    | Linear -> true
    | Constant | Zero -> false
  ;;

  let is_zero = function
    | Zero -> true
    | Constant | Linear -> false
  ;;

  let homogeneous = function
    | Constant -> reject ()
    | Linear | Zero -> ()
  ;;

  let literal value =
    (try Value.Private.check_concrete value with
     | Invalid_argument _ ->
       invalid_arg "Fox: pass traced values explicitly to a custom derivative rule");
    match Value.type_ value with
    | T (Float | Float32 | Bfloat16)
      when (not (Value.Private.is_device value))
           && Iarray.is_empty (Value.dims value)
           && Float.equal (Value.to_float_exn value) 0. -> Zero
    | _ -> Constant
  ;;

  (* Only the data operands contribute to a linear combination. Predicates, indices and
     offsets must be independent of the tangent. *)
  let additive values =
    if List.exists values ~f:is_linear
    then (
      List.iter values ~f:homogeneous;
      Linear)
    else if List.for_all values ~f:is_zero
    then Zero
    else Constant
  ;;

  (* Restrict the tangent-dependent subgraph to homogeneous operations with known
     transposes. Constants can undergo arbitrary operations before being used as
     coefficients. In particular, do not accept predicates made from tangents. *)
  let infer (op : t Op.t) =
    match op with
    | Unary (Neg, x)
    | Transpose x
    | Permute { value = x; axes = _ }
    | Reshape { value = x; dims = _ }
    | Broadcast { value = x; dims = _ }
    | Slice { value = x; dim = _; start = _; stop = _ }
    | Sum { value = x; dims = _; keep_dims = _ }
    | Cast (x, T (Float | Float32 | Bfloat16))
    | Grouped { operation = _; axis = _; value = x }
    | Psum x
    | Pmean x
    | All_gather { value = x; replicas = _ }
    | Psum_scatter { value = x; replicas = _ }
    | Gather { value = x; dim = _; indices = Zero | Constant }
    | Scatter_add { value = x; dim = _; indices = Zero | Constant; size = _ }
    | Take_along_axis { value = x; dim = _; indices = Zero | Constant }
    | Scatter_add_along_axis { value = x; dim = _; indices = Zero | Constant; size = _ }
      -> x
    | Binary ((Add | Sub), _, _) | Concat _ -> additive (Op.to_list op)
    | Select { mask = Zero | Constant; on_true; on_false } ->
      additive [ on_true; on_false ]
    | Index_add { base; dim = _; indices = Zero | Constant; updates } ->
      additive [ base; updates ]
    | Update_slice { base; dim = _; start = Zero | Constant; update } ->
      additive [ base; update ]
    | Binary (Mul, lhs, rhs)
    | Matmul { lhs; rhs; precision = _; out_type = _ }
    | Ragged_dot { lhs; rhs; ids = Zero | Constant; groups = _; mode = _ } ->
      (match lhs, rhs with
       | Zero, Zero -> Zero
       | Linear, Linear -> reject ()
       | Linear, _ | _, Linear -> Linear
       | _ -> Constant)
    | Binary (Div, Linear, (Zero | Constant)) -> Linear
    | _ -> if List.exists (Op.to_list op) ~f:is_linear then reject () else Constant
  ;;
end

let checked ~linear_output ~f =
  let type_id = Type_equal.Id.create ~name:"custom derivative" sexp_of_opaque in
  let tag dependency value =
    Value.create ~type_id ~shape:(Value.shape value) ~value:(~dependency, ~value)
  in
  let lift value =
    match Value.coerce value ~type_id with
    | Some tagged -> tagged
    | None -> ~dependency:(Dependency.literal value), ~value
  in
  let coefficient value =
    let ~dependency, ~value = lift value in
    if Dependency.is_linear dependency then Dependency.reject ();
    value
  in
  let handle op =
    let args = Op.map op ~f:lift in
    let dependency =
      Op.map args ~f:(fun (~dependency, ~value:_) -> dependency) |> Dependency.infer
    in
    let op = Op.map args ~f:(fun (~dependency:_, ~value) -> value) in
    tag dependency (Op.eval (module Value) op)
  in
  let custom (rule : Fox_effect.Private.Unary_rule.t) value =
    let value = coefficient value in
    Some (tag Constant (rule.primal value))
  in
  let rule (rule : Fox_effect.Private.Rule.t) tree =
    let result = rule.primal (Value_tree.map tree ~f:coefficient) in
    Some (Value_tree.map result ~f:(tag Constant))
  in
  let linear x =
    match Value.type_ x with
    | T (Float | Float32 | Bfloat16) -> tag Linear x
    | T (Int64 | Bool) -> tag Constant x
  in
  let f () =
    f ~constant:(Value_tree.map ~f:(tag Constant)) ~linear:(Value_tree.map ~f:linear)
  in
  (* A staged body receives its own binders. Preserve the rule's scope for captured
     coefficients as well, without leaking wrappers to the enclosing trace. *)
  let unwrap x =
    let ~dependency, ~value = lift x in
    if Dependency.is_linear dependency
    then
      invalid_arg
        "Fox.custom_jvp: control flow may only compute tangent-independent coefficients";
    value
  in
  (* Check every operand before forwarding an operation from the body. Even a discarded
     result would otherwise register a step-local variable in the outer linearization if
     the operation used a captured tangent. *)
  let body regions ~f =
    Fox_effect.Private.handle_jvp_with regions ~f ~custom ~rule ~handle:(fun op ->
      tag Constant (Op.eval (module Value) (Op.map op ~f:unwrap)))
  in
  let regions = Control_flow.forwarding ~wrap:(tag Constant) ~unwrap ~handle:body in
  Fox_effect.Private.handle_jvp_with regions ~f ~custom ~rule ~handle
  |> Value_tree.map ~f:(fun x ->
    let ~dependency, ~value = lift x in
    if linear_output then Dependency.homogeneous dependency;
    value)
;;

let checked_primal primal input =
  checked ~linear_output:false ~f:(fun ~constant ~linear:_ -> primal (constant input))
;;

let custom_jvp ~primal ~tangent =
  let tangent ~input ~primal ~tangent:dx =
    checked ~linear_output:true ~f:(fun ~constant ~linear ->
      tangent ~input:(constant input) ~primal:(constant primal) ~tangent:(linear dx))
  in
  Fox_effect.Private.apply_rule
    { primal = checked_primal primal; derivative = Jvp tangent }
;;

let custom_vjp ~primal ~forward ~backward =
  let forward input =
    let tree =
      checked ~linear_output:false ~f:(fun ~constant ~linear:_ ->
        let ~value, ~residuals = forward (constant input) in
        Value_tree.pair value residuals)
    in
    ~value:(Value_tree.get_exn tree "fst"), ~residuals:(Value_tree.get_exn tree "snd")
  in
  let backward ~residuals ~cotangents =
    checked ~linear_output:false ~f:(fun ~constant ~linear:_ ->
      backward ~residuals:(constant residuals) ~cotangents:(constant cotangents))
  in
  Fox_effect.Private.apply_rule
    { primal = checked_primal primal; derivative = Vjp { forward; backward } }
;;
