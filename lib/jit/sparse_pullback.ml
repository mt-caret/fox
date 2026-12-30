open! Core
open! Ox_kernel
open! Fox_core
module Var = Expr.Var
module Eq = Expr.Eq
module X = Openxla.Op
module Shape = Openxla.Shape

type t =
  { logits : Value.t Expr.Atom.t
  ; indices : Value.t Expr.Atom.t
  ; update : Value.t Expr.Atom.t
  ; selected : Var.t
  ; gradient : Var.t
  ; reuse_logits : bool
  ; cap : float option
  }

(* A Triton alias requires a shared buffer. XLA would have to copy a borrowed argument or
   a live intermediate first. Restrict reuse to a private projection and the single-use
   views and conversions between it and the normalizer. *)
let private_projection (expr : Value.t Expr.t) ~get ~capped logits =
  let uses = Hashtbl.create (module Var) in
  let count (atom : Value.t Expr.Atom.t) =
    match atom with
    | Var input -> Hashtbl.incr uses input
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun eq -> List.iter (Op.to_list eq.op) ~f:count);
  Nonempty_list.iter expr.return_vals ~f:count;
  (* The classifier can add a channel bias after its product. Only the logits become
     writable. Check the complete projection path even for a zero bias that XLA may fold
     away. *)
  let class_bias (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> false
    | Var var ->
      (match get var with
       | Some (Op.Broadcast { value; dims }) when Iarray.length dims >= 2 ->
         Iarray.equal Int.equal (Expr.Atom.shape value).dims [: Iarray.last_exn dims :]
       | _ -> false)
  in
  let rec projection expected (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> false
    | Var var ->
      (match Hashtbl.find uses var, get var with
       | Some n, Some (Op.Matmul _) when n = expected -> true
       | Some n, Some (Binary (Add, lhs, rhs)) when n = expected ->
         (class_bias rhs && projection 1 lhs) || (class_bias lhs && projection 1 rhs)
       | Some n, Some (Cast (x, _) | Reshape { value = x; dims = _ }) when n = expected ->
         projection 1 x
       | _ -> false)
  in
  (* The cap and its derivative each read the raw projection once. Both consumers
     disappear in the fused call. *)
  projection (if capped then 2 else 1) logits
;;

(* Sparse online cross entropy selects a few log probabilities per row. Transposing
   [take_along_axis (online_log_softmax x)] gives

   [s = scatter_add_along_axis update]

   [dx = cast (s + exp log_p * broadcast (sum (-s)))]

   Only this exact pullback can reduce [-update] instead of the wide [-s]. Multiple labels
   can name the same class, so the scatter must sum their cotangents. *)
let find (expr : Value.t Expr.t) =
  let equations = expr.equations in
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
  let%bind ~selected, ~indices, ~labels =
    List.find_map equations ~f:(fun { var; op } ->
      match op with
      | Take_along_axis { value = Var value; dim; indices }
        when Var.equal value normalizer && dim = axis ->
        let shape = Expr.Atom.dims indices in
        let%bind () = Option.some_if (Iarray.length shape = axis + 1) () in
        let labels = shape.:(axis) in
        Option.some_if
          (Int.between labels ~low:1 ~high:4
           && Iarray.equal Int.equal shape (Iarray.set dims axis labels))
          (~selected:var, ~indices, ~labels)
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
       (* Transposition elides the reduction along a singleton class axis. *)
       | Some (Unary (Neg, Var value)) when width = 1 && Var.equal value scatter ->
         Some (~sum, ~neg:sum)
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
       | ( Some (Scatter_add_along_axis { value; dim; indices = index; size })
         , Some (Binary (Mul, Var exponent, Var factor)) )
       (* A small capture may be a literal. Require the same variable or literal identity
          in both directions without reading any tensor contents. *)
         when dim = axis
              && size = width
              && Expr.Atom.compare Value.On_id.compare indices index = 0 ->
         let%map ~sum, ~neg = correction ~scatter ~exponent ~factor in
         ( value
         , Var.Set.of_list
             [ normalizer; exponent; scatter; neg; sum; factor; product; var ] )
       | _ -> None)
    | _ -> None
  in
  let cap_and_slope ~gradient ~internal =
    match logits with
    | Value _ -> None
    | Var capped ->
      (match get capped with
       (* The fused row kernel squares the bound in Float32 and sums exponentials without
          subtracting a maximum. In this range the square stays normal and 65536 *
          exp(limit) fits in Float32. Outside it we can still fuse the uncapped part of
          the loss. *)
       | Some (Soft_cap { input = Var raw; limit; part = `Value })
         when Float.between limit ~low:0x1p-63 ~high:20. ->
         let matches ~slope ~dx =
           match get slope, get dx with
           | ( Some (Soft_cap { input = Var source; limit = bound; part = `Slope })
             , Some (Cast (Var v, T Float32)) )
             when Var.equal v gradient && Float.equal limit bound && Var.equal source raw
             -> true
           | _ -> false
         in
         List.find_map equations ~f:(fun { var; op } ->
           match op with
           | Cast (Var product, T Bfloat16) ->
             (match get product with
              | Some (Binary (Mul, Var a, Var b))
                when matches ~slope:a ~dx:b || matches ~slope:b ~dx:a ->
                let hidden = Var.Set.of_list [ capped; a; b; product; gradient ] in
                Some (Expr.Atom.Var raw, Some limit, var, Set.union internal hidden)
              | _ -> None)
           | _ -> None)
       | _ -> None)
  in
  List.find_map equations ~f:(fun { var = gradient; op } ->
    match op with
    | Cast (Var value, T Bfloat16) ->
      let%bind update, internal = match_add value in
      let logits, cap, gradient, internal =
        match cap_and_slope ~gradient ~internal with
        | Some result -> result
        | None -> logits, None, gradient, internal
      in
      (* The unbounded kernel handles one target. The bounded kernel can also accumulate a
         short list without a second scan of the vocabulary. *)
      let%map () = Option.some_if (labels = 1 || Option.is_some cap) () in
      let reuse_logits =
        private_projection expr ~get ~capped:(Option.is_some cap) logits
      in
      { logits; indices; update; selected; gradient; reuse_logits; cap }, internal
    | _ -> None)
;;

let plan (expr : Value.t Expr.t) =
  let open Option.Let_syntax in
  let%bind ( ({ selected; gradient; logits; update; indices; reuse_logits = _; cap = _ }
              as call)
           , internal )
    =
    find expr
  in
  (* Restrict the rewrite to the prefix before the first replay. No operation may cross a
     replay boundary or move its operands outside a barrier. *)
  let prefix, suffix =
    if Map.is_empty expr.replay_blocks
    then expr.equations, []
    else
      List.split_while expr.equations ~f:(fun eq ->
        not (Map.mem expr.replay_blocks eq.var))
  in
  let replaced (eq : Value.t Expr.Eq.t) =
    Set.mem internal eq.var || Var.equal eq.var selected || Var.equal eq.var gradient
  in
  let%bind () = Option.some_if (not (List.exists suffix ~f:replaced)) () in
  let removed, other = List.partition_tf prefix ~f:replaced in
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
  let needs_hidden (eq : Value.t Expr.Eq.t) = List.exists (Op.to_list eq.op) ~f:hidden in
  let arguments = [ logits; update; indices ] in
  let%bind () =
    Option.some_if
      (not
         (List.exists arguments ~f:hidden
          || Nonempty_list.exists expr.return_vals ~f:hidden
          || List.exists other ~f:needs_hidden
          || List.exists suffix ~f:needs_hidden))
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
  let after = if List.is_empty suffix then after else after @ suffix in
  ~before, ~call, ~after
;;

let lower { logits; indices; update; selected; gradient; reuse_logits; cap } ~read env =
  let op atom = fst (read atom ~env) in
  let input = op logits in
  let labels = op indices in
  let cotangent = op update in
  let shape = X.shape input in
  let label_shape = X.shape labels in
  let update_shape = X.shape cotangent in
  let width = Iarray.last_exn (Var.dims gradient) in
  (* Check the actual buffers at the unsafe boundary. Every program consumes one
     contiguous BF16 row and an Int64 label plus Float32 cotangent per target. *)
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
  let block = Int.clamp_exn (Int.ceil_pow2 width) ~min:32 ~max:4096 in
  let last_tile = (width - 1) / block in
  let aliases = if reuse_logits then [: { X.parameter = 0; output = 1 } :] else [::] in
  let ir =
    (match cap with
     | None -> Online_log_softmax_source.loss
     | Some limit ->
       let bits = Float32.to_bits (Float32.of_float limit) in
       String.substr_replace_all
         Online_log_softmax_source.bounded
         ~pattern:"$LIMIT"
         ~with_:(sprintf "0x%08lX" bits))
    |> String.substr_replace_all
         ~pattern:"$LABELS"
         ~with_:(Int.to_string (Iarray.last_exn (Var.dims selected)))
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

let fold ~cuda (expr : Value.t Expr.t) ~init ~read ~f =
  match if cuda then plan expr else None with
  | None -> List.fold expr.equations ~init ~f
  | Some (~before, ~call, ~after) ->
    let env = List.fold before ~init ~f |> lower call ~read in
    List.fold after ~init:env ~f
;;

let%expect_test "fusing a row pullback and reusing a private projection" =
  let show ?limit ?(bias = false) source ~classes ~labels ~f =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 2; classes :]; type_ = T Bfloat16 }
    in
    let indices = Value.indices (Iarray.init (labels * 2) ~f:(fun i -> i % classes)) in
    let loss logits =
      let logits =
        match limit with
        | Some limit -> Value.For_backend.soft_cap logits ~limit ~part:`Value
        | None -> logits
      in
      let indices = Value.reshape indices ~dims:[: 2; labels :] in
      Value.For_backend.online_log_softmax logits
      |> Value.take_along_axis ~indices ~dim:(-1)
      |> Value.sum
      |> f
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let with_bias y =
          if bias
          then (
            let bias = Value.broadcast (Value.scalar_like y 0.25) ~dims:[: classes :] in
            Value.add y (Value.broadcast bias ~dims:(Value.dims y)))
          else y
        in
        match source with
        | `Input -> grad_and_value' ~x:(with_bias x) ~f:loss
        | `Checkpoint -> grad_and_value' ~x ~f:(fun x -> loss (remat ~f:Value.sin x))
        | `Checkpoint_loss -> grad_and_value' ~x ~f:(remat ~f:loss)
        | (`Projection | `Shared | `Returned | `Keep_logits | `Reuse_logits) as use ->
          let ones = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 2; 2 :] in
          let product = Value.matmul ones x in
          let view = Value.reshape product ~dims:[: 1; 2; classes :] in
          let logits = Value.cast (Value.cast view Float32) Bfloat16 in
          let logits = Value.reshape logits ~dims:[: 2; classes :] |> with_bias in
          let value, pullback = vjp' ~primal:logits ~f:loss in
          let gradient = pullback (Value.of_float ~type_:Float32 1.) in
          let value =
            match use with
            | `Projection -> value
            | `Shared -> Value.add value (Value.sum (Value.cast view Float32))
            | `Returned -> product
            | `Keep_logits -> logits
            | `Reuse_logits -> Value.add logits gradient
          in
          ~value, ~gradient)
    in
    match plan expr with
    | None -> print_endline "separate"
    | Some
        ( ~before:_
        , ~call:{ selected
                ; gradient
                ; reuse_logits
                ; cap
                ; logits = _
                ; indices = _
                ; update = _
                }
        , ~after:_ ) ->
      if Option.is_some limit then print_s [%message (cap : float option)];
      print_s
        [%message
          "fused"
            ~selected:(Var.dims selected : int iarray)
            ~gradient:(Var.dims gradient : int iarray)
            (reuse_logits : bool)]
  in
  let scaled x = Value.div x (Value.of_float ~type_:Float32 40.) in
  show ~limit:15. `Projection ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect
    {|
    (cap (15))
    (fused (selected (2 1)) (gradient (2 50304)) (reuse_logits true))
    |}];
  show ~limit:15. ~bias:true `Projection ~classes:8 ~labels:1 ~f:scaled;
  [%expect
    {|
    (cap (15))
    (fused (selected (2 1)) (gradient (2 8)) (reuse_logits true))
    |}];
  show ~bias:true `Input ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false)) |}];
  show ~bias:true `Shared ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false)) |}];
  show ~bias:true `Returned ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false)) |}];
  show ~bias:true `Keep_logits ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false)) |}];
  show ~bias:true `Reuse_logits ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false)) |}];
  show ~limit:20. `Shared ~classes:8 ~labels:1 ~f:scaled;
  [%expect
    {|
    (cap (20))
    (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false))
    |}];
  show ~limit:100. `Projection ~classes:8 ~labels:1 ~f:scaled;
  [%expect
    {|
    (cap ())
    (fused (selected (2 1)) (gradient (2 8)) (reuse_logits false))
    |}];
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
  show `Checkpoint_loss ~classes:50_304 ~labels:1 ~f:scaled;
  [%expect {| separate |}];
  show `Input ~classes:50_304 ~labels:1 ~f:(fun x -> Value.mul x x);
  [%expect {| separate |}];
  show `Input ~classes:50_304 ~labels:2 ~f:scaled;
  [%expect {| separate |}];
  show ~limit:15. `Projection ~classes:50_304 ~labels:3 ~f:scaled;
  [%expect
    {|
    (cap (15))
    (fused (selected (2 3)) (gradient (2 50304)) (reuse_logits true))
    |}];
  show ~limit:15. `Input ~classes:1 ~labels:2 ~f:scaled;
  [%expect
    {|
    (cap (15))
    (fused (selected (2 2)) (gradient (2 1)) (reuse_logits false))
    |}];
  show ~limit:15. `Input ~classes:50_304 ~labels:5 ~f:scaled;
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
  let ~before, ~call:_, ~after = Option.value_exn (plan expr) in
  print_s [%sexp (collectives (before @ after) : string list)];
  [%expect {| (psum pmean) |}]
;;

let%expect_test "a captured label tensor can be embedded before the sparse rewrite" =
  let labels () =
    Tensor.indices [: 0; 2; 0; 1; 1; 2 :]
    |> Tensor.reshape ~dims:[: 2; 3 :]
    |> Value.of_tensor
  in
  let indices = labels () in
  let loss x =
    Value.For_backend.soft_cap x ~limit:15. ~part:`Value
    |> Value.For_backend.online_log_softmax
    |> Value.take_along_axis ~dim:(-1) ~indices
    |> Value.sum
  in
  let in_tree_def =
    Value_tree.Def.leaf_of_shape { dims = [: 2; 8 :]; type_ = T Bfloat16 }
  in
  let expr =
    build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
      grad_and_value' ~x ~f:loss)
    |> Expr.inline_consts ~f:Option.some
  in
  let show expr = print_s [%message "" ~fused:(Option.is_some (plan expr) : bool)] in
  show expr;
  [%expect {| (fused true) |}];
  (* A different tensor in the scatter does not establish that its labels match the
     gather, even if their current contents agree. *)
  let equations =
    List.map expr.equations ~f:(fun (eq : _ Eq.t) ->
      match eq.op with
      | Scatter_add_along_axis scatter ->
        { eq with
          op = Scatter_add_along_axis { scatter with indices = Value (labels ()) }
        }
      | _ -> eq)
  in
  show
    (Expr.create
       ~parameters:expr.parameters
       ~consts:expr.consts
       ~equations
       ~return_vals:expr.return_vals
       ~out_tree_def:expr.out_tree_def);
  [%expect {| (fused false) |}]
;;
