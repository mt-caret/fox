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
    | T (Float | Float32 | Bfloat16 | Int64 | Bool) -> Constant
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
    | Grouped
        { operation = Sum | Mean | All_gather _ | Sum_scatter | Permute _ | All_to_all _
        ; axis = _
        ; value = x
        }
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
       | Linear, (Zero | Constant) | (Zero | Constant), Linear -> Linear
       | Constant, (Zero | Constant) | Zero, Constant -> Constant)
    | Binary (Div, Linear, (Zero | Constant)) -> Linear
    | Binary (Div, (Zero | Constant), (Zero | Constant)) -> Constant
    (* Selecting a coefficient, route or destination with a tangent is nonlinear. *)
    | Binary (Div, _, Linear)
    | Select { mask = Linear; _ }
    | Gather { indices = Linear; _ }
    | Scatter_add { indices = Linear; _ }
    | Take_along_axis { indices = Linear; _ }
    | Scatter_add_along_axis { indices = Linear; _ }
    | Index_add { indices = Linear; _ }
    | Update_slice { start = Linear; _ }
    | Ragged_dot { ids = Linear; _ } -> reject ()
    (* These operations can compute coefficients. A custom call's own derivative handles
       its input directions before the linear equations reach transposition. *)
    | Unary
        ( (Sin | Cos | Sqrt | Exp | Log | Sigmoid | Tanh | Erf | Round_e4m3fn | Round_e5m2)
        , _ )
    | Binary ((Maximum | Minimum | Eq | Gt | Lt), _, _)
    | Cast (_, T (Int64 | Bool))
    | Custom _
    | Random_bits _
    | Argsort _
    | Argmax _
    | Max _
    | Min _
    | Axis_index
    | Group_index _ ->
      if List.exists (Op.to_list op) ~f:is_linear then reject () else Constant
  ;;
end

let check_rule ~map ~linear_output ~f =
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
  let f () = f ~constant:(tag Constant) ~linear in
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
  |> fun result ->
  map result ~f:(fun x ->
    let ~dependency, ~value = lift x in
    if linear_output then Dependency.homogeneous dependency;
    value)
;;

let checked ~linear_output ~f =
  check_rule ~map:Value_tree.map ~linear_output ~f:(fun ~constant ~linear ->
    f ~constant:(Value_tree.map ~f:constant) ~linear:(Value_tree.map ~f:linear))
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

let primitive_jvp
  : (operands:Value.t iarray
     -> primal:Value.t
     -> tangents:Value.t option iarray
     -> Value.t)
      Type_equal.Id.t
  =
  Type_equal.Id.create ~name:"primitive JVP" sexp_of_opaque
;;

type pullback =
  { accumulate_into : int option
  ; apply :
      operands:Value.t iarray
      -> active:bool iarray
      -> cotangent:Value.t
      -> accumulated:Value.t option
      -> Value.t option iarray
  }

let primitive_vjp : pullback Type_equal.Id.t =
  Type_equal.Id.create ~name:"primitive VJP" sexp_of_opaque
;;

let check_shape primitive ~expected ~actual =
  let actual = Value.shape actual in
  if not (Shape.equal expected actual)
  then
    raise_s
      [%message
        "Primitive derivative has the wrong shape or type"
          (primitive : Primitive.t)
          (expected : Shape.t)
          (actual : Shape.t)]
;;

let pushforward primitive ~operands ~primal ~tangents ~transpose =
  let jvp = Primitive.find_exn primitive ~backend:primitive_jvp in
  (* An explicit pullback permits a custom kernel in the pushforward. Only a rule Fox will
     transpose itself must use the checked, homogeneous subset. *)
  let tangent =
    check_rule
      ~map:(fun x ~f -> f x)
      ~linear_output:transpose
      ~f:(fun ~constant ~linear ->
        let direction = if transpose then linear else constant in
        jvp
          ~operands:(Iarray.map operands ~f:constant)
          ~primal:(constant primal)
          ~tangents:(Iarray.map tangents ~f:(Option.map ~f:direction)))
  in
  check_shape primitive ~expected:(Value.shape primal) ~actual:tangent;
  tangent
;;

let pullback primitive ~rule ~accumulated ~operands ~active ~cotangent =
  let gradients =
    check_rule
      ~map:(fun gradients ~f -> Iarray.map gradients ~f:(Option.map ~f))
      ~linear_output:false
      ~f:(fun ~constant ~linear:_ ->
        rule.apply
          ~accumulated:(Option.map accumulated ~f:constant)
          ~operands:(Iarray.map operands ~f:constant)
          ~active
          ~cotangent:(constant cotangent))
  in
  let returned = Iarray.map gradients ~f:Option.is_some in
  if not (Iarray.equal Bool.equal returned active)
  then
    raise_s
      [%message
        "Primitive pullback must return one gradient per active operand"
          (primitive : Primitive.t)
          (active : bool iarray)
          (returned : bool iarray)];
  Iarray.iteri gradients ~f:(fun i gradient ->
    Option.iter gradient ~f:(fun actual ->
      check_shape primitive ~expected:(Value.shape operands.:(i)) ~actual));
  Iarray.to_list gradients |> List.filter_opt
;;
