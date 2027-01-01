open! Core
open! Ox_kernel
open! Fox_core
module Var = Expr.Var
module Eq = Expr.Eq
module X = Openxla.Op
module Shape = Openxla.Shape

type t =
  { logits : Value.t Expr.Atom.t
  ; indices : Var.t
  ; update : Value.t Expr.Atom.t
  ; selected : Var.t
  ; gradient : Var.t
  ; reuse_logits : bool
  }

(* A Triton alias requires a shared buffer. XLA would have to copy a borrowed argument or
   a live intermediate first. Restrict reuse to a private projection and the single-use
   views and conversions between it and the normalizer. *)
let private_projection (expr : Value.t Expr.t) ~get logits =
  let uses = Hashtbl.create (module Var) in
  let count (atom : Value.t Expr.Atom.t) =
    match atom with
    | Var input -> Hashtbl.incr uses input
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun eq -> List.iter (Op.to_list eq.op) ~f:count);
  List.iter expr.regions ~f:(fun call -> List.iter call.operands ~f:count);
  Nonempty_list.iter expr.return_vals ~f:count;
  let rec projection (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> false
    | Var var ->
      (match Hashtbl.find uses var, get var with
       | Some 1, Some (Op.Matmul _) -> true
       | Some 1, Some (Cast (x, _) | Reshape { value = x; dims = _ }) -> projection x
       | _ -> false)
  in
  projection logits
;;

(* Sparse online cross entropy selects one final-axis log probability per row. Transposing
   [take_along_axis (online_log_softmax x)] gives

   [s = scatter_add_along_axis update]

   [dx = cast (s + exp log_p * broadcast (sum (-s)))]

   Only this exact pullback can substitute [-update] for the reduction. *)
let find (expr : Value.t Expr.t) ~(equations : Value.t Eq.t list) =
  let open Option.Let_syntax in
  let%bind ~normalizer, ~logits =
    List.find_map equations ~f:(fun { var; op } ->
      match op with
      | Online_log_softmax logits -> Some (~normalizer:var, ~logits)
      | _ -> None)
  in
  let dims = Var.dims normalizer in
  let axis = Iarray.length dims - 1 in
  let%bind () =
    Option.some_if (axis >= 0 && Int.between dims.:(axis) ~low:1 ~high:65_536) ()
  in
  let width = dims.:(axis) in
  let%bind ~selected, ~indices =
    List.find_map equations ~f:(fun { var; op } ->
      match op with
      | Take_along_axis { value = Var value; dim; indices = Var indices }
        when Var.equal value normalizer
             && dim = axis
             && Iarray.equal Int.equal (Var.dims indices) (Iarray.set dims axis 1) ->
        Some (~selected:var, ~indices)
      | _ -> None)
  in
  let definitions =
    List.map equations ~f:(fun { var; op } -> var, op) |> Var.Map.of_alist_exn
  in
  let get = Map.find definitions in
  let correction ~scatter ~exponent ~factor =
    match get exponent, get factor with
    | Some (Unary (Exp, Var value)), Some (Broadcast { value = Var sum; dims = _ })
      when Var.equal value normalizer ->
      (match get sum with
       | Some (Sum { value = Var neg; dims = `Just [ dim ]; keep_dims = true })
         when dim = axis ->
         (match get neg with
          | Some (Unary (Neg, Var value)) when Var.equal value scatter -> Some (~sum, ~neg)
          | _ -> None)
       | _ -> None)
    | _ -> None
  in
  let match_add var =
    match get var with
    | Some (Binary (Add, Var scatter, Var product)) ->
      (match get scatter, get product with
       | ( Some (Scatter_add_along_axis { value; dim; indices = Var index; size })
         , Some (Binary (Mul, Var exponent, Var factor)) )
         when dim = axis && size = width && Var.equal indices index ->
         let%map ~sum, ~neg = correction ~scatter ~exponent ~factor in
         ( value
         , Var.Set.of_list
             [ normalizer; exponent; scatter; neg; sum; factor; product; var ] )
       | _ -> None)
    | _ -> None
  in
  List.find_map equations ~f:(fun { var = gradient; op } ->
    match op with
    | Cast (Var value, T Bfloat16) ->
      let%map update, internal = match_add value in
      let reuse_logits = private_projection expr ~get logits in
      { logits; indices; update; selected; gradient; reuse_logits }, internal
    | _ -> None)
;;

let plan (expr : Value.t Expr.t) ~equations =
  let open Option.Let_syntax in
  let%bind ( ({ selected; gradient; logits; update; indices; reuse_logits = _ } as call)
           , internal )
    =
    find expr ~equations
  in
  let replaced (eq : Value.t Expr.Eq.t) =
    Set.mem internal eq.var || Var.equal eq.var selected || Var.equal eq.var gradient
  in
  let removed, other = List.partition_tf equations ~f:replaced in
  (* The ordinary lowering infers each result shape. Check the equations we would bypass
     here too, including the broadcast and the dimensions of the update. *)
  let%bind () =
    Option.some_if
      (List.for_all removed ~f:(fun { var; op } ->
         match Op.infer_shape (Op.map op ~f:Expr.Atom.shape) with
         | Ok shape -> Fox_core.Shape.equal shape (Var.shape var)
         | Error _ -> false))
      ()
  in
  (* Keep the ordinary graph if any other output needs an intermediate result. *)
  let hidden (atom : Value.t Expr.Atom.t) =
    match atom with
    | Var var -> Set.mem internal var
    | Value _ -> false
  in
  let needs_hidden (eq : Value.t Expr.Eq.t) =
    (not (replaced eq)) && List.exists (Op.to_list eq.op) ~f:hidden
  in
  let arguments = [ logits; update; Expr.Atom.Var indices ] in
  let%bind () =
    Option.some_if
      (not
         (List.exists arguments ~f:hidden
          || Nonempty_list.exists expr.return_vals ~f:hidden
          || List.exists expr.equations ~f:needs_hidden
          || List.exists expr.regions ~f:(fun call -> List.exists call.operands ~f:hidden)
         ))
      ()
  in
  (* Delay all consumers of the two outputs until the incoming cotangent is available. For
     a nonlinear loss that cotangent can itself depend on the selected log probability. In
     that case keep both passes. *)
  let later = Hash_set.of_list (module Var) [ selected; gradient ] in
  let delayed (atom : Value.t Expr.Atom.t) =
    match atom with
    | Var input -> Hash_set.mem later input
    | Value _ -> false
  in
  (* A collective also depends on the preceding collective, even when they share no data.
     Every replica must reach those rendezvous in the original order. *)
  let delayed_collective = ref false in
  let after, before =
    List.partition_tf other ~f:(fun { var; op } ->
      let collective = Op.is_collective op in
      let wait =
        (collective && !delayed_collective) || List.exists (Op.to_list op) ~f:delayed
      in
      if wait
      then (
        Hash_set.add later var;
        if collective then delayed_collective := true);
      wait)
  in
  let%map () = Option.some_if (not (List.exists arguments ~f:delayed)) () in
  ~before, ~call, ~after
;;

let lower { logits; indices; update; selected; gradient; reuse_logits } ~read env =
  let op atom = fst (read atom ~env) in
  let input = op logits in
  let labels = op (Expr.Atom.Var indices) in
  let cotangent = op update in
  let shape = X.shape input in
  let label_shape = X.shape labels in
  let update_shape = X.shape cotangent in
  let width = Iarray.last_exn (Var.dims gradient) in
  (* Check the actual buffers at the unsafe boundary. Every program consumes one
     contiguous BF16 row, one Int64 label and one Float32 cotangent. *)
  let matches shape var =
    Iarray.equal Int.equal (Shape.dims_iarray shape) (Var.dims var)
  in
  (match
     ( Shape.element_type shape
     , Shape.element_type label_shape
     , Shape.element_type update_shape )
   with
   | BF16, S64, F32
     when matches shape gradient
          && matches label_shape selected
          && matches update_shape selected -> ()
   | _ -> invalid_arg "Fox: unexpected sparse pullback operands");
  let rows = Shape.num_elements shape / width in
  (* Keep a bounded tile of running statistics per block. Reverse the first scan so the
     first gradient stores revisit the most recently read columns. *)
  let block = Int.clamp_exn (Int.ceil_pow2 width) ~min:32 ~max:8192 in
  let last_tile = (width - 1) / block in
  let aliases = if reuse_logits then [: { X.parameter = 0; output = 1 } :] else [::] in
  let ir =
    Online_log_softmax_source.loss
    |> String.substr_replace_all ~pattern:"$WIDTH" ~with_:(Int.to_string width)
    |> String.substr_replace_all ~pattern:"$LAST" ~with_:(Int.to_string (width - 1))
    |> String.substr_replace_all ~pattern:"$BLOCK" ~with_:(Int.to_string block)
    |> String.substr_replace_all ~pattern:"$STEPS" ~with_:(Int.to_string (last_tile + 1))
    |> String.substr_replace_all ~pattern:"$TAIL" ~with_:(Int.to_string last_tile)
  in
  match
    X.unsafe_triton_call
      ~aliases
      ~name:"sparse_loss"
      ~ir
      ~grid:(~x:rows, ~y:1, ~z:1)
      ~num_warps:(Int.max 1 (block / 512))
      ~num_stages:1
      ~results:[: update_shape; shape :]
      [: input; labels; cotangent :]
  with
  | [: y; dx :] ->
    Map.add_exn env ~key:selected ~data:(y, Var.shape selected)
    |> Map.add_exn ~key:gradient ~data:(dx, Var.shape gradient)
  | _ -> assert false
;;

module Env = struct
  type t = (Openxla.Op.t * Fox_core.Shape.t) Expr.Var.Map.t
end

(* Only move equations within a straight-line run. A scan or checkpoint can still observe
   an intermediate from another run, so [plan] checks uses in the whole expression before
   eliding a value or granting an output alias. *)
let fold_cuda (expr : Value.t Expr.t) ~init ~f ~region ~fused =
  let run env equations =
    match plan expr ~equations with
    | None -> List.fold equations ~init:env ~f
    | Some (~before, ~call, ~after) ->
      let env = List.fold before ~init:env ~f in
      List.fold after ~init:(fused env call) ~f
  in
  if List.is_empty expr.regions && Map.is_empty expr.replay_blocks
  then run init expr.equations
  else (
    let flush (env, pending) =
      match pending with
      | [] -> env
      | _ -> run env (List.rev pending)
    in
    Expr.fold
      expr
      ~direction:`Forward
      ~init:(init, [])
      ~primitive:(fun ((env, pending) as acc) eq ->
        if Map.mem expr.replay_blocks eq.var
        then f (flush acc) eq, []
        else env, eq :: pending)
      ~region:(fun acc call -> region (flush acc) call, [])
    |> flush)
;;

let fold ~cuda (expr : Value.t Expr.t) ~init ~read ~region ~f =
  if cuda
  then fold_cuda expr ~init ~f ~region ~fused:(fun env call -> lower call ~read env)
  else Expr.fold expr ~direction:`Forward ~init ~primitive:f ~region
;;

let%expect_test "fusing a row pullback and reusing a private projection" =
  let show source ~classes ~labels ~f =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 2; classes :]; type_ = T Bfloat16 }
    in
    let indices = Value.indices (Iarray.init (labels * 2) ~f:Fn.id) in
    let loss logits =
      let indices = Value.reshape indices ~dims:[: 2; labels :] in
      Value.For_backend.online_log_softmax logits
      |> Value.take_along_axis ~indices ~dim:(-1)
      |> Value.sum
      |> f
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        match source with
        | `Input -> grad_and_value' ~x ~f:loss
        | `Checkpoint -> grad_and_value' ~x ~f:(fun x -> loss (remat ~f:Value.sin x))
        | `Checkpoint_gather ->
          let mesh = Mesh.create ~axes:[: "model", 2 :] ~devices:[: 0; 1 :] in
          let axis = Mesh.axis mesh ~name:"model" in
          let layer shard =
            Value.Parallel.Group.all_gather ~axis ~replay_in_remat:true shard
            |> Value.sum ~dims:(`Just [ 0 ])
            |> Value.sin
          in
          Fox_effect.Private.with_axis_size ~replicas:2 ~f:(fun () ->
            grad_and_value' ~x ~f:(fun x -> loss (remat ~f:layer x)))
        | `Checkpoint_loss -> grad_and_value' ~x ~f:(remat ~f:loss)
        | (`Projection | `Shared | `Returned) as use ->
          let ones = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 2; 2 :] in
          let product = Value.matmul ones x in
          let view = Value.reshape product ~dims:[: 1; 2; classes :] in
          let logits = Value.cast (Value.cast view Float32) Bfloat16 in
          let logits = Value.reshape logits ~dims:[: 2; classes :] in
          let ~value, ~gradient = grad_and_value' ~x:logits ~f:loss in
          let value =
            match use with
            | `Projection -> value
            | `Shared -> Value.add value (Value.sum (Value.cast view Float32))
            | `Returned -> product
          in
          ~value, ~gradient)
    in
    let skip acc _ = acc in
    match
      fold_cuda expr ~init:None ~f:skip ~region:skip ~fused:(fun _ call -> Some call)
    with
    | None -> print_endline "separate"
    | Some { selected; gradient; reuse_logits; _ } ->
      print_s
        [%message
          "fused"
            ~selected:(Var.dims selected : int iarray)
            ~gradient:(Var.dims gradient : int iarray)
            (reuse_logits : bool)]
  in
  let scaled x = Value.div x (Value.of_float ~type_:Float32 40.) in
  show `Input ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits false)) |}];
  show `Projection ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits true)) |}];
  show `Shared ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits false)) |}];
  show `Returned ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits false)) |}];
  show `Checkpoint ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits false)) |}];
  show `Checkpoint_gather ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits false)) |}];
  show `Checkpoint_loss ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| separate |}];
  show `Input ~classes:50_304 ~labels:1 ~f:(fun x -> Value.mul x x);
  [%expect {| separate |}];
  show `Input ~classes:50_304 ~labels:2 ~f:scaled;
  [%expect {| separate |}];
  show `Input ~classes:65_537 ~labels:1 ~f:scaled;
  [%expect {| separate |}]
;;

let%expect_test "fusing the loss preserves the order of replica collectives" =
  let in_tree_def =
    Value_tree.Def.leaf_of_shape { dims = [: 2; 8 :]; type_ = T Bfloat16 }
  in
  let loss logits =
    let indices = Value.indices [: 1; 2 :] |> Value.reshape ~dims:[: 2; 1 :] in
    Value.For_backend.online_log_softmax logits
    |> Value.take_along_axis ~indices ~dim:(-1)
    |> Value.sum
  in
  let expr =
    build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
      let ~value, ~gradient = grad_and_value' ~x ~f:loss in
      let value = Value.Parallel.psum value in
      let mean = Value.Parallel.pmean x in
      ~value, ~gradient:(Value.add gradient mean))
  in
  let collectives equations =
    List.filter_map equations ~f:(fun (eq : _ Eq.t) ->
      match eq.op with
      | Psum _ -> Some "psum"
      | Pmean _ -> Some "pmean"
      | _ -> None)
  in
  let ~before, ~call:_, ~after = Option.value_exn (plan expr ~equations:expr.equations) in
  print_s [%sexp (collectives (before @ after) : string list)];
  [%expect {| (psum pmean) |}]
;;

let%expect_test "fuse between scans and account for logits captured by a later scan" =
  let scan x =
    let step ~carry ~input:_ = ~carry, ~output:[] in
    let ~carry, ~outputs:_ =
      Private.Control_flow.scan
        { steps = 1
        ; reverse = false
        ; init = [ x ]
        ; inputs = [ Value.indices [: 0 :] ]
        ; step
        }
    in
    List.hd_exn carry
  in
  let loss logits =
    let indices = Value.indices [: 1; 2 :] |> Value.reshape ~dims:[: 2; 1 :] in
    Value.For_backend.online_log_softmax logits
    |> Value.take_along_axis ~indices ~dim:(-1)
    |> Value.sum
  in
  let show ~shared =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 2; 8 :]; type_ = T Bfloat16 }
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let ones = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 2; 2 :] in
        let logits = Value.matmul ones (scan x) in
        let ~value, ~gradient = grad_and_value' ~x:logits ~f:loss in
        let residual = scan (if shared then logits else gradient) in
        ~value, ~gradient:(Value.add gradient residual))
    in
    fold_cuda
      expr
      ~init:()
      ~f:(fun () _ -> ())
      ~region:(fun () _ -> print_endline "scan")
      ~fused:(fun () { reuse_logits; _ } ->
        print_s [%message "sparse_loss" (reuse_logits : bool)])
  in
  show ~shared:false;
  [%expect {|
    scan
    (sparse_loss (reuse_logits true))
    scan
    |}];
  show ~shared:true;
  [%expect {|
    scan
    (sparse_loss (reuse_logits false))
    scan
    |}]
;;
