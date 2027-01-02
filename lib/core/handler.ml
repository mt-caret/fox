open! Core
open! Ox_kernel
module Partial_value = Partial_eval.Partial_value

let partially_apply_expr_flat = Partial_eval.partially_apply_expr_flat
let remat_with_policy = Partial_eval.remat
let remat ~f = remat_with_policy ~policy:`Recompute ~f

let flatten_function
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~(f : in_ -> out)
  ~in_tree_def
  ~here
  =
  let out_tree_def = Set_once.create () in
  ( Staged.stage (fun values ->
      let in_tree = Value_tree.unflatten values ~def:in_tree_def in
      let out = f (In.t_of_tree in_tree) in
      let out_tree = Out.tree_of_t out in
      Set_once.set_exn out_tree_def ~here (Value_tree.to_def out_tree);
      Value_tree.flatten out_tree)
  , out_tree_def )
;;

let jvp_with_mode
  ~mode
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~f
  ~(primals : in_)
  ~(tangents : in_)
  =
  let jvp = Jvp.create ~mode in
  let primals_tree, tangents_tree = In.tree_of_t primals, In.tree_of_t tangents in
  let primals_tree_def, tangents_tree_def =
    Value_tree.to_def primals_tree, Value_tree.to_def tangents_tree
  in
  if not ([%compare.equal: Value_tree.Def.t] primals_tree_def tangents_tree_def)
  then invalid_arg "Fox.jvp: primals and tangents must have matching shapes and types";
  let inputs =
    List.zip_exn (Value_tree.flatten primals_tree) (Value_tree.flatten tangents_tree)
    |> List.map ~f:(fun (primal, tangent) ->
      Jvp.Dual_number.to_value (Jvp.dual_number jvp ~primal ~tangent:(Some tangent)))
  in
  let f, out_tree_def =
    flatten_function
      (module In)
      (module Out)
      ~f
      ~in_tree_def:primals_tree_def
      ~here:[%here]
  in
  let f = Staged.unstage f in
  let primals, tangents =
    Jvp.handle jvp ~f:(fun () -> f inputs)
    |> List.map ~f:(Jvp.lift jvp)
    |> List.map ~f:(fun dual_number ->
      match Jvp.Dual_number.tangent dual_number with
      | Some tangent -> Jvp.Dual_number.primal dual_number, tangent
      | None -> invalid_arg "Fox.jvp: only float outputs have tangents")
    |> List.unzip
  in
  let out_tree_def = Set_once.get_exn out_tree_def in
  ( ~value:(Out.t_of_tree (Value_tree.unflatten primals ~def:out_tree_def))
  , ~tangent:(Out.t_of_tree (Value_tree.unflatten tangents ~def:out_tree_def)) )
;;

let jvp input output ~f ~primals ~tangents =
  jvp_with_mode ~mode:`Forward input output ~f ~primals ~tangents
;;

let jvp' ~f ~primal ~tangent =
  jvp (module Value) (module Value) ~f ~primals:primal ~tangents:tangent
;;

let derivative ~f ~x =
  let ~value:_, ~tangent = jvp' ~f ~primal:x ~tangent:(Value.scalar_like x 1.) in
  tangent
;;

let rec nth_order_derivative ~n ~f ~x =
  match n with
  | 0 -> f x
  | _ -> derivative ~f:(fun x -> nth_order_derivative ~n:(n - 1) ~f ~x) ~x
;;

(* TODO: could [Expr.t] instead be something like [(in_, out) Expr.t], storing the modules
   internally? *)
let build_expr
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~f
  ~in_tree_def
  =
  let staging = Staging.create () in
  let parameters =
    Value_tree.Def.flatten in_tree_def
    |> List.map ~f:(fun shape -> Staging.fresh_var staging ~shape)
  in
  let f, out_tree_def =
    flatten_function (module In) (module Out) ~f ~in_tree_def ~here:[%here]
  in
  let f = Staged.unstage f in
  let result =
    Staging.handle staging ~f:(fun () ->
      List.map parameters ~f:(Staging.value_of_var staging) |> f)
  in
  Staging.finish
    staging
    ~parameters
    ~outputs:result
    ~out_tree_def:(Set_once.get_exn out_tree_def)
;;

let build_expr' ~f ~in_dims =
  build_expr (module Value) (module Value) ~f ~in_tree_def:(Value.tree_def ~dims:in_dims)
;;

let materializer ~blocks =
  match Map.is_empty blocks with
  | true -> Fn.id
  | false -> Partial_eval.materializer ()
;;

(* Stage everything that a checkpointed equation emits in one block, including the
   residuals it recomputes. *)
let replayer ~blocks =
  match Map.is_empty blocks with
  | true -> fun _ ~f -> f ()
  | false ->
    let replay = Staging.replayer () in
    fun var ~f ->
      (match Map.find blocks var with
       | None -> f ()
       | Some block -> replay ~block ~f)
;;

let eval_program_flat
  ?(checkpoints = Expr.Var.Map.empty)
  (expr : (Value.t, _) Expr.program)
  (input : Value.t list)
  ~blocks
  ~call
  =
  let blocks = Option.value blocks ~default:expr.replay_blocks in
  let materialize = materializer ~blocks in
  let replay = replayer ~blocks in
  let restore = Remat_scope.restore checkpoints in
  let run var ~f = restore var ~f:(fun () -> replay var ~f) in
  let eval_atom (atom : Value.t Expr.Atom.t) ~env =
    match atom with
    | Var var -> Map.find_exn env var
    | Value value -> materialize value
  in
  let env =
    List.map2_exn expr.parameters input ~f:(fun parameter value ->
      if not (Shape.equal (Expr.Var.shape parameter) (Value.shape value))
      then
        invalid_arg
          [%string
            "Fox.eval_expr: input shape or type mismatch for %{Expr.Var.name parameter}"];
      parameter, value)
    |> Expr.Var.Map.of_alist_exn
    |> Map.merge_disjoint_exn expr.consts
  in
  let region env { Expr.Region.after = _; operands; results; body } =
    run (Nonempty_list.hd results) ~f:(fun () ->
      let operands = List.map operands ~f:(eval_atom ~env) in
      let values = call ~materialize body operands in
      List.fold2_exn
        (Nonempty_list.to_list results)
        values
        ~init:env
        ~f:(fun env var value -> Map.add_exn env ~key:var ~data:value))
  in
  let env =
    Expr.fold
      expr
      ~direction:`Forward
      ~init:env
      ~region
      ~primitive:(fun env { var; op } ->
        run var ~f:(fun () ->
          let result = Op.map op ~f:(eval_atom ~env) |> Op.eval (module Value) in
          Map.add_exn env ~key:var ~data:result))
  in
  Nonempty_list.map expr.return_vals ~f:(eval_atom ~env) |> Nonempty_list.to_list
;;

let rec eval_expr_flat (expr : Value.t Expr.t) input =
  eval_program_flat expr input ~blocks:None ~call:(fun ~materialize:_ body operands ->
    match body with
    | Expr.Cond { inputs; on_true; on_false } ->
      Control_flow.call_cond
        ~inputs
        ~true_captures:(List.length on_true.parameters - inputs)
        ~on_true:(eval_expr_flat on_true)
        ~on_false:(eval_expr_flat on_false)
        operands
    | Expr.Scan { steps; reverse; carry; items; body } ->
      Control_flow.call_scan
        ~steps
        ~reverse
        ~carry
        ~items
        ~body:(eval_expr_flat body)
        operands)
;;

let apply_linear ~materialize (body : Partial_eval.Linear_call.t) values =
  let residuals = List.map body.residuals ~f:materialize in
  body.apply ~residuals values
;;

let eval_linear expr ~blocks input =
  eval_program_flat expr input ~blocks:(Some blocks) ~call:apply_linear
;;

let eager_scan request =
  let { Control_flow.Scan.steps; reverse; init; inputs; step = _ } = request in
  let body = Staging.trace_scan request in
  let carry_count = List.length init in
  let output_shapes =
    Nonempty_list.to_list body.return_vals
    |> Fn.flip List.drop carry_count
    |> List.map ~f:Expr.Atom.shape
  in
  let slice i x =
    let dims = Value.dims x in
    let dims = Iarray.sub dims ~pos:1 ~len:(Iarray.length dims - 1) in
    Value.slice x ~dim:0 ~start:i ~stop:(i + 1) |> Value.reshape ~dims
  in
  let rec loop k carry outputs =
    if k = steps
    then ~carry, ~outputs
    else (
      let i = if reverse then steps - k - 1 else k in
      let result = eval_expr_flat body (carry @ List.map inputs ~f:(slice i)) in
      let #(next, items) = List.split_n result carry_count in
      let outputs = List.map2_exn items outputs ~f:List.cons in
      loop (k + 1) next outputs)
  in
  let ~carry, ~outputs = loop 0 init (List.map output_shapes ~f:(fun _ -> [])) in
  let stack shape xs =
    let xs = if reverse then xs else List.rev xs in
    match Nonempty_list.of_list xs with
    | None ->
      Control_flow.Scan.prepend 0 shape |> Tensor.zeros_of_shape |> Value.of_tensor
    | Some xs ->
      let dims = (Control_flow.Scan.prepend 1 shape).dims in
      Nonempty_list.map xs ~f:(Value.reshape ~dims) |> Value.concat ~dim:0
  in
  ~carry, ~outputs:(List.map2_exn output_shapes outputs ~f:stack)
;;

let eager_cond request =
  let ~on_true, ~on_false = Staging.trace_cond request in
  let predicate = Tensor.item_exn Bool (Value.to_tensor_exn request.predicate) in
  eval_expr_flat (if predicate then on_true else on_false) request.inputs
;;

let eval_with ~f ~handle =
  let rec run : type a. (unit -> a) -> a =
    fun f ->
    Control_flow.handle
      ~scan:(fun request -> run (fun () -> eager_scan request))
      ~cond:(fun request -> run (fun () -> eager_cond request))
      ~f:(fun () -> Fox_effect.handle ~f ~handle)
  in
  run f
;;

let eval ~f =
  eval_with ~f ~handle:(fun op ->
    Op.map op ~f:Value.to_tensor_exn
    |> Op.eval (module Tensor : Operators_intf.S with type t = Tensor.t)
    |> Value.of_tensor)
;;

let eval_expr
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  (expr : Value.t Expr.t)
  (input : in_)
  : out
  =
  In.tree_of_t input
  |> Value_tree.flatten
  |> eval_expr_flat expr
  |> Value_tree.unflatten ~def:expr.out_tree_def
  |> Out.t_of_tree
;;

let eval_expr' = eval_expr (module Value) (module Value)

let evaluate_body ((body, marks) : Staging.Derivative.t) =
  eval_program_flat
    ~checkpoints:marks.checkpoints
    body
    ~blocks:(Some marks.replays)
    ~call:(fun ~materialize:_ f -> f)
;;

let trace_body = Staging.Derivative.trace ~evaluate:evaluate_body ~primal:eval_expr_flat

let pushforward_regions =
  Region_ad.rules
    ~direction:`Forward
    ~evaluate:evaluate_body
    ~trace:trace_body
    ~differentiate:(fun { expr; blocks; primal_outputs = _ } ->
      trace_body
        ~shapes:(List.map expr.parameters ~f:Expr.Var.shape)
        ~f:(eval_linear expr ~blocks))
;;

let linearize
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~(f : in_ -> out)
  ~(primals : in_)
  =
  let primals_tree = In.tree_of_t primals in
  let primals_tree_def = Value_tree.to_def primals_tree in
  let primals =
    Value_tree.flatten primals_tree
    |> List.map ~f:(fun value -> Partial_value.Known value)
  in
  let primals_length = List.length primals in
  let inputs =
    List.append
      primals
      (List.mapi primals ~f:(fun i primal ->
         Partial_value.Unknown
           { name = [%string "a_%{i#Int}"]; shape = Partial_value.shape primal }))
  in
  let%tydi { primal_outputs; expr; blocks } =
    partially_apply_expr_flat inputs ~f:(fun inputs ->
      let #(primals, tangents) = List.split_n inputs primals_length in
      let ~value:out_primal, ~tangent:out_tangent =
        jvp_with_mode
          ~mode:(`Linearize pushforward_regions)
          (module In)
          (module Out)
          ~f
          ~primals:(Value_tree.unflatten primals ~def:primals_tree_def |> In.t_of_tree)
          ~tangents:(Value_tree.unflatten tangents ~def:primals_tree_def |> In.t_of_tree)
      in
      let out_primal_tree = Out.tree_of_t out_primal in
      let out_tree_def = Value_tree.to_def out_primal_tree in
      let out_tangent_tree = Out.tree_of_t out_tangent in
      [%test_eq: Value_tree.Def.t] out_tree_def (Value_tree.to_def out_tangent_tree);
      ( Value_tree.flatten out_primal_tree
      , Value_tree.flatten out_tangent_tree
      , out_tree_def ))
  in
  let output =
    Value_tree.unflatten primal_outputs ~def:expr.out_tree_def |> Out.t_of_tree
  in
  let f_lin (tangents : in_) =
    In.tree_of_t tangents
    |> Value_tree.flatten
    |> eval_linear expr ~blocks
    |> Value_tree.unflatten ~def:expr.out_tree_def
    |> Out.t_of_tree
  in
  output, f_lin
;;

let linearize' ~f ~primals = linearize (module Value) (module Value) ~f ~primals

let reshape_if_needed value ~dims =
  if [%equal: int iarray] (Value.dims value) dims
  then value
  else Value.reshape value ~dims
;;

(* A broadcast repeats an input along new leading axes and stretched singleton axes. Its
   transpose sums the contributions from all of those positions. *)
let sum_to_dims cotangent ~dims =
  let expanded = Value.dims cotangent in
  let padding = Iarray.length expanded - Iarray.length dims in
  let axes =
    Iarray.filter_mapi expanded ~f:(fun i size ->
      Option.some_if (i < padding || size <> dims.:(i - padding)) i)
    |> Iarray.to_list
    |> Nonempty_list.of_list
  in
  match axes with
  | None -> cotangent
  | Some axes ->
    Value.sum cotangent ~dims:(`Just axes) ~keep_dims:true |> reshape_if_needed ~dims
;;

(* A shared weight has a single matrix, possibly behind singleton batch axes. For Y = X W,
   fold batch and row axes into one contracted axis of X^T dY. This avoids materializing
   one [inputs; outputs] gradient per batch element. The left operand uses the same rule
   on dY^T and the transposed right operand. *)
let shared_matrix dims =
  let batch_rank = Iarray.length dims - 2 in
  Iarray.for_alli dims ~f:(fun i n -> i >= batch_rank || n = 1)
;;

let flatten_rows x =
  let dims = Value.dims x in
  let last = Iarray.length dims - 1 in
  let rows = Iarray.foldi dims ~init:1 ~f:(fun i n d -> if i = last then n else n * d) in
  Value.reshape x ~dims:[: rows; dims.:(last) :]
;;

let transpose_matmul_same_type ~precision ~side var v cotangent =
  let matmul = Value.matmul ~precision in
  let dims = Expr.Var.dims var in
  let ~lhs, ~rhs =
    match side with
    | `Left -> ~lhs:dims, ~rhs:(Value.dims v)
    | `Right -> ~lhs:(Value.dims v), ~rhs:dims
  in
  match side, lhs, rhs with
  (* A single matrix acting on a vector needs no temporary axes. *)
  | `Left, [: _ :], [: _; _ :] -> matmul cotangent (Value.transpose v)
  | `Right, [: _; _ :], [: _ :] -> matmul (Value.transpose v) cotangent
  | _ ->
    (* Restore the row and column axes of vector operands before applying dA = dY @ B^T or
       dB = A^T @ dY over the broadcast batch. *)
    let shape = Matmul_shape.create_exn ~lhs ~rhs in
    let dy = reshape_if_needed cotangent ~dims:shape.matrix_output in
    let shared_product ~lhs ~rhs =
      matmul (Value.transpose (flatten_rows lhs)) (flatten_rows rhs)
    in
    (match side with
     | `Left ->
       let b = reshape_if_needed v ~dims:shape.rhs in
       if shared_matrix shape.lhs && not (shared_matrix shape.rhs)
       then shared_product ~lhs:(Value.transpose dy) ~rhs:(Value.transpose b)
       else matmul dy (Value.transpose b) |> sum_to_dims ~dims:shape.lhs
     | `Right ->
       let a = reshape_if_needed v ~dims:shape.lhs in
       if shared_matrix shape.rhs && not (shared_matrix shape.lhs)
       then shared_product ~lhs:a ~rhs:dy
       else matmul (Value.transpose a) dy |> sum_to_dims ~dims:shape.rhs)
    |> reshape_if_needed ~dims
;;

let transpose_matmul ~precision ~(out_type : Type.Packed.t option) ~side var v cotangent =
  let transpose = transpose_matmul_same_type ~precision ~side var in
  (* A custom tangent can contain a widening product directly. Keep the upstream Float32
     cotangent through the product and any reduction of broadcast axes. *)
  match out_type, Value.type_ v with
  | Some (T Float32), T Bfloat16 ->
    Value.cast (transpose (Value.cast v Float32) cotangent) Bfloat16
  | _ -> transpose v cotangent
;;

(* The transpose can visit disjoint slices of a split projection in any order (for
   example, right-to-left when bound sequentially, or left-to-right when passed as
   labelled function arguments). Keep disjoint slices on the same axis sorted by [start]
   and materialize them with one [Value.concat]. On an overlap or change of axis,
   materialize the accumulated pieces and resume ordinary addition in arrival order. *)
module Gradient = struct
  type piece =
    { start : int
    ; stop : int
    ; value : Value.t
    }

  type t =
    | Full of Value.t
    | Slices of
        { dim : int
        ; pieces : piece Nonempty_list.t
        }

  let insert_disjoint (pieces : piece Nonempty_list.t) (piece : piece) =
    let rec loop = function
      | [] -> Some [ piece ]
      | ({ start; stop; _ } as head) :: tail ->
        if piece.stop <= start
        then Some (piece :: head :: tail)
        else if piece.start >= stop
        then Option.map (loop tail) ~f:(fun rest -> head :: rest)
        else None
    in
    match loop (Nonempty_list.to_list pieces) with
    | Some (first :: rest) -> Some Nonempty_list.(first :: rest)
    | Some [] | None -> None
  ;;

  let value var = function
    | Full x -> x
    | Slices { dim; pieces } ->
      let dims = Expr.Var.dims var in
      let pad sample size =
        Value.broadcast (Value.scalar_like sample 0.) ~dims:(Iarray.set dims dim size)
      in
      let sample = (Nonempty_list.hd pieces).value in
      let rec assemble cursor acc = function
        | [] ->
          let tail = dims.:(dim) - cursor in
          let acc = if tail > 0 then pad sample tail :: acc else acc in
          List.rev acc
        | { start; stop; value } :: rest ->
          let gap = start - cursor in
          let acc = if gap > 0 then pad sample gap :: acc else acc in
          assemble stop (value :: acc) rest
      in
      let segments = assemble 0 [] (Nonempty_list.to_list pieces) in
      let x =
        match segments with
        | [ single ] -> single
        | first :: rest -> Value.concat Nonempty_list.(first :: rest) ~dim
        | [] -> assert false
      in
      (match pieces with
       | [ _ ] -> x
       | _ :: _ :: _ ->
         (* Each piece would have received at least one positive padding zero. Preserve
            the resulting sign even when x contains negative zeros. *)
         Value.add x (Value.broadcast (Value.scalar_like x 0.) ~dims:(Value.dims x)))
  ;;

  let accumulate ~ct_env var next =
    Map.update ct_env var ~f:(fun previous ->
      match previous, next with
      | None, _ -> next
      | Some (Slices { dim; pieces }), Slices { dim = next_dim; pieces = [ piece ] }
        when dim = next_dim ->
        (match insert_disjoint pieces piece with
         | Some merged -> Slices { dim; pieces = merged }
         | None -> Full (Value.add (value var (Slices { dim; pieces })) (value var next)))
      | Some previous, _ -> Full (Value.add (value var previous) (value var next)))
  ;;
end

let eval_expr_transposed
  (expr : (Value.t, Partial_eval.Linear_call.t) Expr.program)
  args
  ~cotangents
  ~blocks
  =
  (* Only replay values read by the transpose. For example, the tangent of [x @ w] can
     contain a known [x @ zero] summand whose value the pullback never needs. *)
  let materialize = materializer ~blocks in
  let replay = replayer ~blocks in
  let accum_gradient ~ct_env var value = Gradient.accumulate ~ct_env var (Full value) in
  let find ct_env var = Map.find ct_env var |> Option.map ~f:(Gradient.value var) in
  (* A staged pullback can produce a missing cotangent with one scalar constant.
     Differentiating a constant function also works with no operation handler at all. *)
  let cotangent ct_env var =
    find ct_env var
    |> Option.value_or_thunk ~default:(fun () ->
      let shape = Expr.Var.shape var in
      if Staging.is_active () then Jvp.broadcast_zero shape else Jvp.zero_tangent shape)
  in
  let ct_env =
    List.zip_exn (Nonempty_list.to_list expr.return_vals) cotangents
    |> List.fold ~init:Expr.Var.Map.empty ~f:(fun ct_env (return_val, cotangent) ->
      match return_val with
      | Value _ ->
        (* A constant output does not depend on the inputs, so its cotangent contributes
           nothing to their gradients. *)
        ct_env
      | Var var -> accum_gradient ~ct_env var cotangent)
  in
  let region
    ct_env
    ({ after = _; operands; results; body } :
      (_, Partial_eval.Linear_call.t) Expr.Region.t)
    =
    if not (Nonempty_list.exists results ~f:(Map.mem ct_env))
    then ct_env
    else
      replay (Nonempty_list.hd results) ~f:(fun () ->
        let cotangents =
          Nonempty_list.to_list results |> List.map ~f:(cotangent ct_env)
        in
        let ct_env = Nonempty_list.fold results ~init:ct_env ~f:Map.remove in
        let gradients = apply_linear ~materialize body cotangents in
        List.fold2_exn operands gradients ~init:ct_env ~f:(fun ct_env atom gradient ->
          match atom with
          | Expr.Atom.Value _ -> ct_env
          | Var var -> accum_gradient ~ct_env var gradient))
  in
  let transpose = Expr.fold expr ~direction:`Reverse ~init:ct_env ~region in
  let ct_env =
    transpose ~primitive:(fun ct_env { var; op } ->
      (* An unused result has no path to the output. Transposing it with a numerical zero
         could replay a failed operation or introduce a NaN. *)
      Option.value_map (find ct_env var) ~default:ct_env ~f:(fun cotangent ->
        replay var ~f:(fun () ->
          (* All uses of this result have contributed their cotangents. Keep only the
             gradients still needed by earlier equations. *)
          let ct_env = Map.remove ct_env var in
          match op with
          | Unary (Neg, Var var) -> accum_gradient ~ct_env var (Value.neg cotangent)
          | Binary (Add, Var var, Value _) | Binary (Add, Value _, Var var) ->
            accum_gradient ~ct_env var cotangent
          | Binary (Add, Var v1, Var v2) ->
            let ct_env = accum_gradient ~ct_env v1 cotangent in
            accum_gradient ~ct_env v2 cotangent
          | Binary (Sub, Var var, Value _) -> accum_gradient ~ct_env var cotangent
          | Binary (Sub, Value _, Var var) ->
            accum_gradient ~ct_env var (Value.neg cotangent)
          | Binary (Sub, Var v1, Var v2) ->
            let ct_env = accum_gradient ~ct_env v1 cotangent in
            accum_gradient ~ct_env v2 (Value.neg cotangent)
          | Binary (Mul, Var var, Value v) | Binary (Mul, Value v, Var var) ->
            accum_gradient ~ct_env var (Value.mul (materialize v) cotangent)
          | Binary (Div, Var var, Value v) ->
            accum_gradient ~ct_env var (Value.div cotangent (materialize v))
          | Select { mask = Value mask; on_true; on_false } ->
            let mask = materialize mask in
            (* The mask depends only on the primals. Each branch receives its selected
               entries of the cotangent, even if both branches refer to the same var. *)
            let zero =
              Value.scalar_like cotangent 0.
              |> Value.broadcast ~dims:(Value.dims cotangent)
            in
            let ct_env =
              match on_true with
              | Value _ -> ct_env
              | Var var ->
                accum_gradient
                  ~ct_env
                  var
                  (Value.select ~mask ~on_true:cotangent ~on_false:zero)
            in
            (match on_false with
             | Value _ -> ct_env
             | Var var ->
               accum_gradient
                 ~ct_env
                 var
                 (Value.select ~mask ~on_true:zero ~on_false:cotangent))
          | Fused_qkv
              { qkv = Value qkv
              ; cos = Value cos
              ; sin = Value sin
              ; eps
              ; query_scale
              ; pass = `Tangent (Var var)
              } ->
            Value.For_backend.fused_qkv
              (materialize qkv)
              ~cos:(materialize cos)
              ~sin:(materialize sin)
              ~eps
              ~query_scale
              ~pass:(`Backward cotangent)
            |> accum_gradient ~ct_env var
          | Fused_attention
              { qkv = Value qkv
              ; seed = Value seed
              ; rate
              ; window
              ; pass = `Tangent (Var var)
              } ->
            Value.For_backend.fused_attention
              (materialize qkv)
              ~seed:(materialize seed)
              ~rate
              ~window
              ~pass:(`Backward cotangent)
            |> accum_gradient ~ct_env var
          | Quartet_linear
              { input = Value input
              ; weight = Value weight
              ; key = Value key
              ; pass = Tangent { input = dx; weight = dw }
              } ->
            let input = materialize input in
            let weight = materialize weight in
            let key = materialize key in
            let add ct_env ~wrt = function
              | Expr.Atom.Value _ -> ct_env
              | Var var ->
                Value.For_backend.quartet_linear
                  ~key
                  ~weight
                  ~pass:(Backward { cotangent; wrt })
                  input
                |> accum_gradient ~ct_env var
            in
            add (add ct_env ~wrt:`Input dx) ~wrt:`Weight dw
          | Fused_grouped_attention
              { inputs = { query = Value query; key = Value key; value = Value value }
              ; documents
              ; window
              ; pass = Tangent directions
              } ->
            let inputs : _ Grouped_attention.projections =
              { query = materialize query
              ; key = materialize key
              ; value = materialize value
              }
            in
            let documents =
              Option.map
                documents
                ~f:(fun ({ starts; slots_per_row } : _ Grouped_attention.documents) ->
                  match starts with
                  | Value starts ->
                    { Grouped_attention.starts = materialize starts; slots_per_row }
                  | Var _ ->
                    invalid_arg
                      "Fox.fused_grouped_attention: document starts cannot have tangents")
            in
            let add ct_env ~wrt = function
              | Expr.Atom.Value _ -> ct_env
              | Var var ->
                Value.For_backend.fused_grouped_attention
                  { inputs; documents; window; pass = Backward { cotangent; wrt } }
                |> accum_gradient ~ct_env var
            in
            let ct_env = add ct_env ~wrt:`Query directions.query in
            let ct_env = add ct_env ~wrt:`Key directions.key in
            add ct_env ~wrt:`Value directions.value
          | Fused_layer_norm
              { input = Value input
              ; weight = Value weight
              ; eps
              ; kind
              ; pass = Tangent { input = dx; weight = dw }
              } ->
            (* A residual path may have already contributed to dx. Pass that term into the
               kernel to avoid another full activation read and write. Both results must
               describe the same call so XLA can share them. *)
            let skip =
              match dx with
              | Var var -> find ct_env var
              | Value _ -> None
            in
            let input = materialize input in
            let weight = materialize weight in
            let gradient wrt =
              Value.For_backend.fused_layer_norm
                input
                ~kind
                ~weight
                ~eps
                ~pass:(Backward { cotangent; skip; wrt })
            in
            let ct_env =
              match dx with
              | Value _ -> ct_env
              | Var var -> Map.set ct_env ~key:var ~data:(Full (gradient `Input))
            in
            (match dw with
             | Value _ -> ct_env
             | Var var -> accum_gradient ~ct_env var (gradient `Weight))
          | Ragged_dot { lhs = Var var; rhs = Value rhs; ids = Value ids; groups; mode }
            ->
            let dot = Value.For_backend.ragged_dot ~ids:(materialize ids) ~groups in
            let rhs = materialize rhs in
            (match mode with
             | `Matmul -> dot ~mode:`Matmul_transposed ~lhs:cotangent ~rhs
             | `Matmul_transposed -> dot ~mode:`Matmul ~lhs:cotangent ~rhs
             | `Outer_sum -> dot ~mode:`Matmul_transposed ~lhs:rhs ~rhs:cotangent)
            |> accum_gradient ~ct_env var
          | Ragged_dot { lhs = Value lhs; rhs = Var var; ids = Value ids; groups; mode }
            ->
            let dot = Value.For_backend.ragged_dot ~ids:(materialize ids) ~groups in
            let lhs = materialize lhs in
            (match mode with
             | `Matmul -> dot ~mode:`Outer_sum ~lhs ~rhs:cotangent
             | `Matmul_transposed -> dot ~mode:`Outer_sum ~lhs:cotangent ~rhs:lhs
             | `Outer_sum -> dot ~mode:`Matmul ~lhs ~rhs:cotangent)
            |> accum_gradient ~ct_env var
          | Matmul { lhs = Var var; rhs = Value v; precision; out_type } ->
            accum_gradient
              ~ct_env
              var
              (transpose_matmul
                 ~precision
                 ~out_type
                 ~side:`Left
                 var
                 (materialize v)
                 cotangent)
          | Matmul { lhs = Value v; rhs = Var var; precision; out_type } ->
            accum_gradient
              ~ct_env
              var
              (transpose_matmul
                 ~precision
                 ~out_type
                 ~side:`Right
                 var
                 (materialize v)
                 cotangent)
          | Fp8_pullback { value = Var var; format; scale } ->
            (* The approximation belongs to the backward computation only. There is no
               linear JVP whose transpose rounds its incoming cotangent. *)
            let round =
              match format with
              | `E4m3fn -> Value.For_backend.scaled_e4m3fn
              | `E5m2 -> Value.For_backend.scaled_e5m2
            in
            let rounded =
              Fox_effect.Private.custom_jvp
                cotangent
                ~primal:(fun dy -> round dy ~factor:scale)
                ~tangent:(fun ~input:_ ~primal:_ _ -> Operators_intf.Fp8.unsupported ())
            in
            accum_gradient ~ct_env var rounded
          | Grouped { operation; axis; value = Var var } ->
            let operation = Op.Collective.transpose operation in
            let cotangent =
              Op.eval (module Value) (Grouped { operation; axis; value = cotangent })
            in
            accum_gradient ~ct_env var cotangent
          (* Both replica reductions have symmetric matrices. Their adjoints communicate
             the incoming cotangents across the same replicas. *)
          | Psum (Var var) -> accum_gradient ~ct_env var (Value.Parallel.psum cotangent)
          | Pmean (Var var) -> accum_gradient ~ct_env var (Value.Parallel.pmean cotangent)
          | All_gather { value = Var var; replicas = _ } ->
            accum_gradient ~ct_env var (Value.Parallel.psum_scatter cotangent)
          | Psum_scatter { value = Var var; replicas = _ } ->
            accum_gradient ~ct_env var (Value.Parallel.all_gather cotangent)
          | Transpose (Var var) -> accum_gradient ~ct_env var (Value.transpose cotangent)
          | Permute { value = Var var; axes } ->
            Value.permute cotangent ~axes:(Op.inverse_permutation_exn axes)
            |> accum_gradient ~ct_env var
          | Sum { value = Var var; dims = _; keep_dims = _ }
            when Iarray.mem (Expr.Var.dims var) 0 ~equal:Int.equal ->
            (* An empty slice or gather contributes nothing. *)
            ct_env
          | Sum { value = Var var; dims; keep_dims } ->
            let var_shape = Expr.Var.shape var in
            (match keep_dims with
             | true -> cotangent
             | false ->
               (* When dims aren't kept, there are situations where broadcasting to the
                  input dimension doesn't work e.g. a sum s.t. [ 2; 3 ] -> [ 2 ] *)
               let shape_if_dims_were_kept =
                 Op.infer_shape_exn (Op.Sum { value = var_shape; dims; keep_dims = true })
               in
               Value.reshape cotangent ~dims:(Shape.dims shape_if_dims_were_kept))
            |> Value.broadcast ~dims:(Shape.dims var_shape)
            |> accum_gradient ~ct_env var
          | Broadcast { value = Var var; dims = _ } ->
            sum_to_dims cotangent ~dims:(Expr.Var.dims var) |> accum_gradient ~ct_env var
          | Reshape { value = Var var; dims = _ } ->
            Value.reshape cotangent ~dims:(Expr.Var.dims var)
            |> accum_gradient ~ct_env var
          | Slice { value = Var var; dim; start; stop } ->
            if Iarray.mem (Value.dims cotangent) 0 ~equal:Int.equal
            then ct_env
            else (
              let slice =
                Gradient.Slices { dim; pieces = [ { start; stop; value = cotangent } ] }
              in
              (* Keep checkpointed slices inside their replay blocks. *)
              if Map.is_empty blocks
              then Gradient.accumulate ~ct_env var slice
              else accum_gradient ~ct_env var (Gradient.value var slice))
          | Concat { values; dim } ->
            (* Even a constant operand consumes its segment of the cotangent. *)
            Nonempty_list.fold values ~init:(ct_env, 0) ~f:(fun (ct_env, start) atom ->
              let stop = start + (Expr.Atom.dims atom).:(dim) in
              let ct_env =
                match atom with
                | Value _ -> ct_env
                | Var var ->
                  Value.slice cotangent ~dim ~start ~stop |> accum_gradient ~ct_env var
              in
              ct_env, stop)
            |> fst
          | Cast (Var var, _) ->
            let (T type_) = (Expr.Var.shape var).type_ in
            Value.cast cotangent type_ |> accum_gradient ~ct_env var
          | Take_along_axis { value = Var var; dim; indices = Value indices } ->
            Value.scatter_add_along_axis
              cotangent
              ~dim
              ~indices:(materialize indices)
              ~size:(Expr.Var.dims var).:(dim)
            |> accum_gradient ~ct_env var
          | Scatter_add_along_axis
              { value = Var var; dim; indices = Value indices; size = _ } ->
            Value.take_along_axis cotangent ~dim ~indices:(materialize indices)
            |> accum_gradient ~ct_env var
          | Update_slice { base; dim; start = Value start; update } ->
            let start = materialize start in
            let dims = Expr.Atom.dims update in
            let ct_env =
              match base with
              | Value _ -> ct_env
              | Var var ->
                let update = Value.broadcast (Value.scalar_like cotangent 0.) ~dims in
                Value.update_slice cotangent ~dim ~start ~update
                |> accum_gradient ~ct_env var
            in
            (match update with
             | Value _ -> ct_env
             | Var var ->
               (* Clamp the start before adding offsets. Clamping individual indices would
                  duplicate an endpoint when bounds checks are disabled. *)
               let width = dims.:(dim) in
               let last = (Value.dims cotangent).:(dim) - width in
               let start =
                 Value.maximum
                   (Value.of_i64 #0L)
                   (Value.minimum start (Value.of_i64 (I64.of_int last)))
               in
               let indices =
                 Value.add
                   (Value.broadcast start ~dims:[: width :])
                   (Value.indices (Iarray.init width ~f:Fn.id))
               in
               Value.gather cotangent ~dim ~indices |> accum_gradient ~ct_env var)
          | Gather { value = Var var; dim; indices = Value indices } ->
            Value.scatter_add
              cotangent
              ~dim
              ~indices:(materialize indices)
              ~size:(Expr.Var.dims var).:(dim)
            |> accum_gradient ~ct_env var
          | Index_add { base; dim; indices = Value indices; updates } ->
            (* Either tangent may be a known zero. Only replay the indices when the update
               needs its cotangent. *)
            let ct_env =
              match base with
              | Value _ -> ct_env
              | Var var -> accum_gradient ~ct_env var cotangent
            in
            (match updates with
             | Value _ -> ct_env
             | Var var ->
               Value.gather cotangent ~dim ~indices:(materialize indices)
               |> accum_gradient ~ct_env var)
          | Scatter_add { value = Var var; dim; indices = Value indices; size = _ } ->
            Value.gather cotangent ~dim ~indices:(materialize indices)
            |> accum_gradient ~ct_env var
          (* Nonlinear primitives are differentiated by JVP before this pass. Only their
             linear tangent equations have a transpose. *)
          | Unary
              ( ( Neg
                | Sin
                | Cos
                | Sqrt
                | Exp
                | Log
                | Sigmoid
                | Tanh
                | Erf
                | Round_e4m3fn
                | Round_e5m2 )
              , _ )
          | Binary ((Add | Sub | Mul | Div | Maximum | Minimum | Eq | Gt | Lt), _, _)
          | Argsort _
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
          | Fused_qkv _
          | Fused_attention _
          | Fused_grouped_attention _
          | Fused_layer_norm _
          | Ragged_dot _
          | Quartet_linear _
          | Random_bits _
          | Cast _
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
          | Gather _
          | Index_add _
          | Scatter_add _ ->
            raise_s
              [%message
                "Invalid var/val op combination"
                  (op : Value.t Expr.Atom.t Op.t)
                  ~expr:(Expr.to_string_hum expr ~value_to_string:Value.to_string)])))
  in
  List.map args ~f:(cotangent ct_env)
;;

let pullback_regions =
  Region_ad.rules
    ~direction:`Reverse
    ~evaluate:evaluate_body
    ~trace:trace_body
    ~differentiate:(fun { expr; blocks; primal_outputs = _ } ->
      let shapes =
        Nonempty_list.to_list expr.return_vals |> List.map ~f:Expr.Atom.shape
      in
      trace_body ~shapes ~f:(fun cotangents ->
        eval_expr_transposed expr expr.parameters ~cotangents ~blocks))
;;

let vjp
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ~(f : in_ -> out)
  ~(primals : in_)
  =
  let primals_tree = In.tree_of_t primals in
  let primals_tree_def = Value_tree.to_def primals_tree in
  let primals =
    Value_tree.flatten primals_tree
    |> List.map ~f:(fun value -> Partial_value.Known value)
  in
  let primals_length = List.length primals in
  let tangent_vars =
    List.mapi primals ~f:(fun i primal ->
      { Expr.Var.name = [%string "a_%{i#Int}"]; shape = Partial_value.shape primal })
  in
  let inputs =
    List.append primals (List.map tangent_vars ~f:(fun var -> Partial_value.Unknown var))
  in
  let%tydi { primal_outputs; expr; blocks } =
    partially_apply_expr_flat inputs ~f:(fun inputs ->
      let #(primals, tangents) = List.split_n inputs primals_length in
      let ~value:out_primal, ~tangent:out_tangent =
        jvp_with_mode
          ~mode:(`Reverse pullback_regions)
          (module In)
          (module Out)
          ~f
          ~primals:(Value_tree.unflatten primals ~def:primals_tree_def |> In.t_of_tree)
          ~tangents:(Value_tree.unflatten tangents ~def:primals_tree_def |> In.t_of_tree)
      in
      let out_primal_tree = Out.tree_of_t out_primal in
      let out_tree_def = Value_tree.to_def out_primal_tree in
      let out_tangent_tree = Out.tree_of_t out_tangent in
      [%test_eq: Value_tree.Def.t] out_tree_def (Value_tree.to_def out_tangent_tree);
      ( Value_tree.flatten out_primal_tree
      , Value_tree.flatten out_tangent_tree
      , out_tree_def ))
  in
  let output =
    Value_tree.unflatten primal_outputs ~def:expr.out_tree_def |> Out.t_of_tree
  in
  let f_vjp (cotangents : out) =
    let cotangents_tree = Out.tree_of_t cotangents in
    if not
         ([%compare.equal: Value_tree.Def.t]
            (Value_tree.to_def cotangents_tree)
            expr.out_tree_def)
    then invalid_arg "Fox.vjp: cotangents must match the output shapes and types";
    match
      eval_expr_transposed
        expr
        tangent_vars
        ~blocks
        ~cotangents:(Value_tree.flatten cotangents_tree)
      |> Value_tree.unflatten ~def:primals_tree_def
      |> In.t_of_tree
    with
    | in_ -> in_
    | exception exn ->
      Exn.reraise
        exn
        (Sexp.to_string_hum
           [%message
             (exn : exn) ~expr:(Expr.to_string_hum expr ~value_to_string:Value.to_string)])
  in
  output, f_vjp
;;

let vjp' ~f ~primal = vjp (module Value) (module Value) ~f ~primals:primal

let grad_and_value
  (type in_)
  (module In : Treeable_intf.S with type t = in_)
  ~(f : in_ -> Value.t)
  ~x
  =
  let y, f_vjp = vjp (module In) (module Value) ~f ~primals:x in
  ~value:y, ~gradient:(f_vjp (Value.scalar_like y 1.))
;;

let grad_and_value' ~f ~x = grad_and_value (module Value) ~f ~x

let grad module_ ~f ~x =
  let ~value:_, ~gradient:grad = grad_and_value module_ ~f ~x in
  grad
;;

let grad' ~f ~x = grad (module Value) ~f ~x
