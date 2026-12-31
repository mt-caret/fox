open! Core
open! Ox_kernel
open! Fox_core
module Var = Expr.Var
module Eq = Expr.Eq
module X = Openxla.Op
module Shape = Openxla.Shape

type t =
  { logits : Value.t Expr.Atom.t
  ; pre_bias : Value.t Expr.Atom.t option
  ; offsets : Value.t Expr.Atom.t option
  ; indices : Value.t Expr.Atom.t
  ; update : Value.t Expr.Atom.t
  ; selected : Var.t
  ; gradient : Var.t
  ; reuse_logits : bool
  ; cap : float option
  }

type offset_layout =
  | Shared
  | Grouped of { rows_per_group : int }

(* The CUDA grid flattens all axes except the vocabulary. A grouped table repeats each
   vector of offsets over a contiguous run of rows. Other broadcasts use ordinary XLA
   operations. The same test protects the buffers at the unsafe boundary. *)
let offset_layout ~logits ~offsets =
  match logits, offsets with
  | dims, [: width :] when (not (Iarray.is_empty dims)) && Iarray.last_exn dims = width ->
    Some Shared
  | [: groups; rows; width :], [: g; 1; columns :]
    when g = groups
         && columns = width
         && groups > 0
         && rows > 0
         && rows <= 0x7fff_ffff / groups -> Some (Grouped { rows_per_group = rows })
  | _ -> None
;;

(* A Triton alias requires a shared buffer. XLA would have to copy a borrowed argument or
   a live intermediate first. Restrict reuse to a private projection and the single-use
   views and conversions between it and the normalizer. *)
let private_projection (expr : Value.t Expr.t) ~get ~capped ~update logits =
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
         (match offset_layout ~logits:dims ~offsets:(Expr.Atom.shape value).dims with
          | Some Shared -> true
          | Some (Grouped { rows_per_group }) -> rows_per_group > 1
          | None -> false)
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
  (* A copy gate may read a target or gate column to compute the incoming cotangent. A
     single-use column passed through a cap cannot alias an exported view. Follow the
     cotangent's dependencies so that a later read still prevents reuse. *)
  let prior_columns raw =
    let dims = Var.dims raw in
    let axis = Iarray.length dims - 1 in
    let live = Hashtbl.create (module Var) in
    let mark (atom : Value.t Expr.Atom.t) =
      match atom with
      | Var input -> Hashtbl.incr live input
      | Value _ -> ()
    in
    let column var =
      match Hashtbl.find live var, get var with
      | ( Some 1
        , Some
            ( Op.Slice { value = Var source; dim; start = _; stop = _ }
            | Take_along_axis { value = Var source; dim; indices = _ } ) ) ->
        axis >= 0
        && Var.equal raw source
        && dim = axis
        && dims.:(axis) > 1
        && Iarray.equal Int.equal (Var.dims var) (Iarray.set dims axis 1)
      | _ -> false
    in
    let needed = Hash_set.create (module Var) in
    let require (atom : Value.t Expr.Atom.t) =
      match atom with
      | Var input -> Hash_set.add needed input
      | Value _ -> ()
    in
    let capped = Hash_set.create (module Var) in
    require update;
    mark update;
    Nonempty_list.iter expr.return_vals ~f:mark;
    List.iter (List.rev expr.equations) ~f:(fun { var; op } ->
      (* A stopped derivative can leave an unused cap slope. Only prune dead arithmetic,
         keeping every index check, collective and replay live. *)
      let arithmetic =
        match op with
        | Soft_cap _ | Unary _ | Binary _ | Cast _ | Reshape _ -> true
        | _ -> false
      in
      let inputs = Op.to_list op in
      if (not arithmetic) || Hashtbl.mem live var || Map.mem expr.replay_blocks var
      then List.iter inputs ~f:mark;
      if Hash_set.mem needed var
      then (
        List.iter inputs ~f:require;
        match op with
        | Soft_cap { input = Var x; part = `Value; limit = _ } -> Hash_set.add capped x
        | _ -> ()));
    Hash_set.count capped ~f:column
  in
  (* The cap and its derivative each read the raw projection once. Both consumers
     disappear in the fused call. *)
  match logits, capped with
  | Expr.Atom.Var raw, true ->
    let expected =
      match Hashtbl.find uses raw with
      | Some n when n > 2 -> 2 + prior_columns raw
      | _ -> 2
    in
    projection expected logits
  | Value _, true -> false
  | _, false -> projection 1 logits
;;

(* Recognize log_softmax (float32 (soft_cap logits) + broadcast offsets). In particular
   the offset comes after rounding to BF16. A pre-cap channel bias remains part of the raw
   projection and is differentiated through the cap. *)
let adjusted_normalizer ~(get : Var.t -> Value.t Expr.Atom.t Op.t option) normalizer =
  let open Option.Let_syntax in
  let dims = Var.dims normalizer in
  let axis = Iarray.length dims - 1 in
  let last dim = dim = -1 || dim = axis in
  let sub var =
    match get var with
    | Some (Binary (Sub, Var lhs, Var rhs)) -> Some (~lhs, ~rhs)
    | _ -> None
  in
  let expansion var =
    match get var with
    | Some (Broadcast { value = Var source; dims = _ }) -> Some source
    | _ -> None
  in
  let%bind () = Option.some_if (axis >= 0) () in
  let%bind ~lhs:shifted, ~rhs:log_total_rows = sub normalizer in
  let%bind ~lhs:scores, ~rhs:peak_rows = sub shifted in
  let%bind peak = expansion peak_rows in
  let%bind () =
    match get peak with
    | Some (Max { value = Var x; dims = `Just [ dim ]; keep_dims = true })
      when last dim && Var.equal x scores -> Some ()
    | _ -> None
  in
  let%bind log_total = expansion log_total_rows in
  let%bind total =
    match get log_total with
    | Some (Unary (Log, Var total)) -> Some total
    | _ -> None
  in
  let%bind weights =
    match get total with
    | Some (Sum { value = Var x; dims = `Just [ dim ]; keep_dims = true }) when last dim
      -> Some x
    | _ -> None
  in
  let%bind () =
    match get weights with
    | Some (Unary (Exp, Var x)) when Var.equal x shifted -> Some ()
    | _ -> None
  in
  let%bind ~wide, ~rows =
    match get scores with
    | Some (Binary (Add, Var wide, Var rows)) -> Some (~wide, ~rows)
    | _ -> None
  in
  let%bind ~logits, ~offsets =
    match get wide, get rows with
    | Some (Cast (logits, T Float32)), Some (Broadcast { value; dims = _ })
      when (match Expr.Atom.shape value with
            | { type_ = T Float32; dims = offsets } ->
              Option.is_some (offset_layout ~logits:dims ~offsets)
            | _ -> false)
           && Fox_core.Shape.equal (Expr.Atom.shape logits) { dims; type_ = T Bfloat16 }
      -> Some (~logits, ~offsets:value)
    | _ -> None
  in
  (* The ordinary log_softmax accepts more shapes than the CUDA row grid. *)
  let%bind () =
    Op.infer_shape (Online_log_softmax (Expr.Atom.shape logits))
    |> Result.ok
    |> Option.map ~f:ignore
  in
  let extra =
    Var.Set.of_list
      [ log_total_rows
      ; log_total
      ; total
      ; weights
      ; shifted
      ; peak_rows
      ; peak
      ; scores
      ; wide
      ; rows
      ]
  in
  Some (~normalizer, ~logits, ~offsets:(Some offsets), ~extra)
;;

let row_tiles width =
  let block = Int.clamp_exn (Int.ceil_pow2 width) ~min:32 ~max:4096 in
  ~block, ~last_tile:((width - 1) / block)
;;

(* Two tiles of 4,096 columns fit across the reduction for these sampled vocabularies. A
   separate projection per group is important here. A shared bias may be folded into a
   GEMM epilogue, changing where the product is rounded. *)
let retainable ~logits ~bias =
  match logits, offset_layout ~logits ~offsets:bias with
  | [: groups; _; (6144 | 8192) as width :], Some (Grouped { rows_per_group }) ->
    let ~block:_, ~last_tile = row_tiles width in
    groups > 1 && rows_per_group > 1 && last_tile = 1
  | _ -> false
;;

(* Keep the copy head's early reads of the biased logits. Passing the product and channel
   bias separately lets XLA avoid materializing the complete biased matrix or protecting
   it with a copy before the gradient write. *)
let grouped_projection (call : t) ~(get : Var.t -> Value.t Expr.Atom.t Op.t option) =
  let rec per_group (atom : Value.t Expr.Atom.t) =
    match atom with
    | Value _ -> false
    | Var x ->
      (match get x with
       | None | Some (Gather _) -> true
       | Some (Reshape { value; dims = _ } | Cast (value, _)) -> per_group value
       | _ -> false)
  in
  match call.logits, call.offsets, call.cap with
  | Var sum, Some offsets, Some _ when call.reuse_logits ->
    let dims = Var.dims sum in
    let bias = Expr.Atom.dims offsets in
    (match get sum with
     | Some (Binary (Add, (Var product as logits), Var broadcast))
       when retainable ~logits:dims ~bias ->
       (match get product, get broadcast with
        | Some (Matmul _), Some (Broadcast { value; dims = expanded })
          when Iarray.equal Int.equal expanded dims
               && Fox_core.Shape.equal (Var.shape product) { dims; type_ = T Bfloat16 }
               && Fox_core.Shape.equal
                    (Expr.Atom.shape value)
                    { dims = bias; type_ = T Bfloat16 }
               && per_group value ->
          { call with logits; pre_bias = Some value; reuse_logits = false }
        | _ -> call)
     | _ -> call)
  | _ -> call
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
  let definitions =
    lazy (List.map equations ~f:(fun { var; op } -> var, op) |> Var.Map.of_alist_exn)
  in
  let get var = Map.find (Lazy.force definitions) var in
  let%bind ~normalizer, ~logits, ~offsets, ~extra =
    List.find_map equations ~f:(fun { var; op } ->
      match op with
      | Online_log_softmax logits ->
        Some (~normalizer:var, ~logits, ~offsets:None, ~extra:Var.Set.empty)
      | Take_along_axis { value = Var normalizer; indices = _; dim = _ } ->
        adjusted_normalizer ~get normalizer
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
      let internal = Set.union internal extra in
      let%bind logits, cap, gradient, internal =
        match cap_and_slope ~gradient ~internal with
        | Some _ as result -> result
        | None ->
          Option.some_if (Option.is_none offsets) (logits, None, gradient, internal)
      in
      (* The unbounded kernel handles one target. The bounded kernel can also accumulate a
         short list without a second scan of the vocabulary. *)
      let%map () = Option.some_if (labels = 1 || Option.is_some cap) () in
      let reuse_logits =
        private_projection expr ~get ~capped:(Option.is_some cap) ~update logits
      in
      let call =
        { logits
        ; pre_bias = None
        ; offsets
        ; indices
        ; update
        ; selected
        ; gradient
        ; reuse_logits
        ; cap
        }
      in
      grouped_projection call ~get, internal
    | _ -> None)
;;

let plan (expr : Value.t Expr.t) =
  let open Option.Let_syntax in
  let%bind ( ({ selected
              ; gradient
              ; logits
              ; pre_bias
              ; offsets
              ; update
              ; indices
              ; reuse_logits = _
              ; cap = _
              } as call)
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
  let arguments =
    [ logits; update; indices ] @ Option.to_list offsets @ Option.to_list pre_bias
  in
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

(* Subtract the largest column offset after adding the offsets to the rounded logits. For
   finite data the maximum is then in [-limit, limit] up to Float32 rounding. Even a
   rounding error as large as the bound keeps both exp and the sum in range. XLA computes
   the shift once per vector of offsets. *)
let adjusted_kernel layout ~biased ir =
  let adjusted = Option.is_some layout in
  let ~setup, ~table =
    match layout with
    | None | Some Shared ->
      ~setup:"%shift = tt.load %maximum : !tt.ptr<f32>", ~table:"%offsets"
    | Some (Grouped { rows_per_group }) ->
      let setup =
        sprintf
          {ttir|%%group_size = arith.constant %d : i32
    %%group = arith.divui %%row, %%group_size : i32
    %%group64 = arith.extui %%group : i32 to i64
    %%start_col = arith.muli %%group64, %%width : i64
    %%table = tt.addptr %%offsets, %%start_col : !tt.ptr<f32>, i64
    %%peak = tt.addptr %%maximum, %%group : !tt.ptr<f32>, i32
    %%shift = tt.load %%peak : !tt.ptr<f32>|ttir}
          rows_per_group
      in
      ~setup, ~table:"%table"
  in
  let optional key body text =
    String.substr_replace_all text ~pattern:key ~with_:(if adjusted then body else "")
  in
  let bias key body fallback text =
    String.substr_replace_all text ~pattern:key ~with_:(if biased then body else fallback)
  in
  ir
  |> bias "$BIAS_PARAMETER" "%pre_bias: !tt.ptr<bf16>," ""
  |> bias
       "$BIAS_SETUP"
       {ttir|%pre_base = tt.addptr %pre_bias, %start_col : !tt.ptr<bf16>, i64
    %bias_bases = tt.splat %pre_base : !tt.ptr<bf16> -> !ptrs|ttir}
       ""
  (* Preserve both BF16 rounding boundaries. Bias enters before the smooth cap, whereas a
     sampling correction is added after the cap in Float32. *)
  |> bias
       "$ADD_TILE"
       {ttir|%bias_ptr$ID = tt.addptr %bias_bases, %col$ID : !ptrs, !columns
      %pre$ID = tt.load %bias_ptr$ID, %valid$ID, %pad : !ptrs
      %float_pre$ID = arith.extf %pre$ID : !logits to !values
      %float_x$ID = arith.extf %x$ID : !logits to !values
      %pre_sum$ID = arith.addf %float_x$ID, %float_pre$ID : !values
      %pre_round$ID = arith.truncf %pre_sum$ID : !values to !logits
      %raw_x$ID = arith.extf %pre_round$ID : !logits to !values|ttir}
       "%raw_x$ID = arith.extf %x$ID : !logits to !values"
  |> bias
       "$ADD_LABEL"
       {ttir|%pre_address = tt.addptr %pre_base, %target : !tt.ptr<bf16>, i32
      %pre_y = tt.load %pre_address : !tt.ptr<bf16>
      %yf = arith.extf %label : bf16 to f32
      %pre_yf = arith.extf %pre_y : bf16 to f32
      %pre_add = arith.addf %yf, %pre_yf : f32
      %pre_bf = arith.truncf %pre_add : f32 to bf16
      %raw_y = arith.extf %pre_bf : bf16 to f32|ttir}
       "%raw_y = arith.extf %label : bf16 to f32"
  |> optional "$EXTRA_PARAMETERS" "%offsets: !tt.ptr<f32>, %maximum: !tt.ptr<f32>,"
  |> optional
       "$SETUP"
       {ttir|$READ_SHIFT
    %offset_bases = tt.splat $TABLE : !tt.ptr<f32> -> !offset_ptrs
    %shifts = tt.splat %shift : f32 -> !values|ttir}
  |> optional
       "$ADJUST_TILE"
       {ttir|%offset_ptr$ID = tt.addptr %offset_bases, %col$ID : !offset_ptrs, !columns
      %bias$ID = tt.load %offset_ptr$ID, %valid$ID, %zero : !offset_ptrs
      %biased$ID = arith.addf %z$ID, %bias$ID : !values
      %adjusted$ID = arith.subf %biased$ID, %shifts : !values|ttir}
  |> optional
       "$ADJUST_LABEL"
       {ttir|%target_offset = tt.addptr $TABLE, %target : !tt.ptr<f32>, i32
      %target_bias = tt.load %target_offset : !tt.ptr<f32>
      %label_score = arith.addf %y, %target_bias : f32
      %adjusted_y = arith.subf %label_score, %shift : f32|ttir}
  |> String.substr_replace_all ~pattern:"$READ_SHIFT" ~with_:setup
  |> String.substr_replace_all ~pattern:"$TABLE" ~with_:table
  |> String.substr_replace_all
       ~pattern:"$SCORE"
       ~with_:(if adjusted then "%adjusted$ID" else "%z$ID")
  |> String.substr_replace_all
       ~pattern:"$LABEL_SCORE"
       ~with_:(if adjusted then "%adjusted_y" else "%y")
;;

(* Both scans visit the tail first when summing and the head first when writing. Hold the
   two tiles across the reduction only when both fit, and share the exact loading,
   rounding and repeated-label arithmetic with the general loop. [$ID] distinguishes the
   local SSA names in the two unrolled copies. *)
let bounded_kernel layout ~retained =
  let open Online_log_softmax_source in
  let read = adjusted_kernel layout ~biased:retained read_tile in
  let tile ~id ~mass source =
    source
    |> String.substr_replace_all ~pattern:"$MASS" ~with_:mass
    |> String.substr_replace_all ~pattern:"$ID" ~with_:id
  in
  let read ~id ~mass ~index =
    tile read ~id ~mass |> String.substr_replace_all ~pattern:"$INDEX" ~with_:index
  in
  let write ~id ~mass = tile write_tile ~id ~mass in
  let ~description, ~normalize, ~pullback =
    if retained
    then (
      let description =
        {ttir|// Both 4096-column halves are private to this block. Preserve the original sum
// order and keep both probabilities and reciprocal square roots for the VJP.
|ttir}
      in
      let normalize =
        read ~id:"1" ~mass:"%probability1" ~index:"%tail"
        ^ read ~id:"0" ~mass:"%probability0" ~index:"%begin"
        ^ "    %partials = arith.addf %probability1, %probability0 : !values"
      in
      let pullback =
        write ~id:"0" ~mass:"%probability0" ^ write ~id:"1" ~mass:"%probability1"
      in
      ~description, ~normalize, ~pullback)
    else (
      let description =
        {ttir|// Reduce a row without holding all its logits across a block-wide barrier.
// Revisit the tiles in reverse order for the sparse pullback.
|ttir}
      in
      let normalize =
        {ttir|    %partials = scf.for %i = %begin to %steps step %step
        iter_args(%s = %zero) -> (!values) : i32 {
      %j = arith.subi %tail, %i : i32
|ttir}
        ^ read ~id:"" ~mass:"%probability" ~index:"%j"
        ^ {ttir|      %next_s = arith.addf %s, %probability : !values
      scf.yield %next_s : !values
    }|ttir}
      in
      let pullback =
        "    scf.for %i = %begin to %steps step %step : i32 {\n"
        ^ read ~id:"" ~mass:"%exp" ~index:"%i"
        ^ write ~id:"" ~mass:"%exp"
        ^ "    }"
      in
      ~description, ~normalize, ~pullback)
  in
  description ^ adjusted_kernel layout ~biased:retained bounded
  |> String.substr_replace_all ~pattern:"$NORMALIZE" ~with_:normalize
  |> String.substr_replace_all ~pattern:"$PULLBACK" ~with_:(String.rstrip pullback)
;;

let lower
  { logits; pre_bias; offsets; indices; update; selected; gradient; reuse_logits; cap }
  ~read
  env
  =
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
  let ~inputs, ~layout =
    match offsets with
    | None -> ~inputs:[: input; labels; cotangent :], ~layout:None
    | Some offsets ->
      let terms = op offsets in
      let terms_shape = X.shape terms in
      let dims = Shape.dims_iarray terms_shape in
      let layout =
        match
          ( Shape.element_type terms_shape
          , offset_layout ~logits:(Shape.dims_iarray shape) ~offsets:dims )
        with
        | F32, Some layout -> layout
        | _ -> invalid_arg "Fox: expected one Float32 offset per class in each group"
      in
      let axis = Iarray.length dims - 1 in
      let maximum = X.reduce_max_iarray terms ~axes:[: axis :] ~keep_dims:false in
      ~inputs:[: input; labels; cotangent; terms; maximum :], ~layout:(Some layout)
  in
  let inputs =
    match pre_bias with
    | None -> inputs
    | Some bias ->
      let operand = op bias in
      let input = X.shape operand in
      let dims = Shape.dims_iarray input in
      (match layout, cap, Shape.element_type input with
       | Some (Grouped { rows_per_group }), Some _, BF16
         when (not reuse_logits)
              && rows_per_group = (Shape.dims_iarray shape).:(1)
              && retainable ~logits:(Shape.dims_iarray shape) ~bias:dims ->
         Iarray.append inputs [: operand :]
       | _ -> invalid_arg "Fox: unexpected grouped classifier bias")
  in
  let rows = Shape.num_elements shape / width in
  (* Keep a bounded tile of running statistics per block. Reverse the first scan so the
     first gradient stores revisit the most recently read columns. *)
  let ~block, ~last_tile = row_tiles width in
  let aliases = if reuse_logits then [: { X.parameter = 0; output = 1 } :] else [::] in
  let ir =
    (match cap with
     | None -> Online_log_softmax_source.loss
     | Some limit ->
       let bits = Float32.to_bits (Float32.of_float limit) in
       let source = bounded_kernel layout ~retained:(Option.is_some pre_bias) in
       String.substr_replace_all source ~pattern:"$LIMIT" ~with_:(sprintf "0x%08lX" bits))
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
      inputs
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
  let show ?limit ?(bias = false) ?(adjust = false) source ~classes ~labels ~f =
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
      let log_p =
        match adjust with
        | false -> Value.For_backend.online_log_softmax logits
        | true ->
          let x = Value.cast logits Float32 in
          let offsets = Value.broadcast (Value.scalar_like x 1.) ~dims:[: classes :] in
          Value.add x (Value.broadcast offsets ~dims:(Value.dims x))
          |> Value.log_softmax ~dim:(-1)
      in
      log_p |> Value.take_along_axis ~indices ~dim:(-1) |> Value.sum |> f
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
                ; pre_bias = _
                ; offsets = _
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
  show ~limit:15. ~bias:true ~adjust:true `Projection ~classes:6144 ~labels:3 ~f:scaled;
  [%expect
    {|
    (cap (15))
    (fused (selected (2 3)) (gradient (2 6144)) (reuse_logits true))
    |}];
  show ~adjust:true `Projection ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| separate |}];
  show ~adjust:true ~limit:21. `Projection ~classes:8 ~labels:1 ~f:scaled;
  [%expect {| separate |}];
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

let%expect_test "a classifier can share one vector of offsets per group" =
  let show dims =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 3; 5; 17 :]; type_ = T Bfloat16 }
    in
    let indices = Value.indices (Iarray.init 15 ~f:Fn.id) in
    let loss logits =
      let capped = Value.For_backend.soft_cap logits ~limit:15. ~part:`Value in
      let x = Value.cast capped Float32 in
      let offsets = Value.broadcast (Value.scalar_like x 1.) ~dims in
      let indices = Value.reshape indices ~dims:[: 3; 5; 1 :] in
      Value.add x (Value.broadcast offsets ~dims:(Value.dims x))
      |> Value.log_softmax ~dim:(-1)
      |> Value.take_along_axis ~indices ~dim:(-1)
      |> Value.sum
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        grad_and_value' ~x ~f:loss)
    in
    match plan expr with
    | None -> print_endline "separate"
    | Some (~before:_, ~call, ~after:_) ->
      let offsets = (Expr.Atom.shape (Option.value_exn call.offsets)).dims in
      print_s [%message "fused" (offsets : int iarray)]
  in
  show [: 3; 1; 17 :];
  [%expect {| (fused (offsets (3 1 17))) |}];
  show [: 1; 5; 17 :];
  [%expect {| separate |}];
  show [: 3; 5; 17 :];
  [%expect {| separate |}]
;;

let%expect_test "classifier columns used to construct the incoming cotangent" =
  let show usage =
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: 2; 8 :]; type_ = T Bfloat16 }
    in
    let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L ]; [ 7L ] ]) in
    let cap x = Value.For_backend.soft_cap x ~limit:15. ~part:`Value in
    let loss x =
      cap x
      |> Value.For_backend.online_log_softmax
      |> Value.take_along_axis ~dim:1 ~indices
      |> Value.sum
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let left = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 2; 2 :] in
        let raw = Value.matmul left x in
        let gate = Value.slice raw ~dim:1 ~start:7 ~stop:8 in
        let target = Value.take_along_axis raw ~dim:1 ~indices in
        let slope = Value.For_backend.soft_cap gate ~limit:15. ~part:`Slope in
        let tangent =
          Value.mul slope (Value.broadcast (Value.scalar_like slope 0.) ~dims:[: 2; 1 :])
        in
        let incoming =
          Value.sum (Value.cast (Value.sub (cap gate) (cap target)) Float32)
        in
        let value, pullback = vjp' ~primal:raw ~f:loss in
        let gradient = pullback incoming in
        let value =
          match usage with
          | `Private -> value
          | `Return -> raw
          | `View -> Value.reshape raw ~dims:[: 16 :]
          | `Column -> Value.reshape gate ~dims:[: 2 :]
          | `Tangent -> tangent
          | `Read_later -> Value.add raw gradient
          | `Other_column -> cap (Value.slice raw ~dim:1 ~start:0 ~stop:1)
          | `Replay ->
            let layer y = Value.sin (Value.add y raw) in
            grad' ~x ~f:(fun y -> Value.sum (remat ~f:layer y))
        in
        ~value, ~gradient)
    in
    match plan expr with
    | None -> print_endline "separate"
    | Some (~before:_, ~call, ~after:_) ->
      print_s [%message "fused" ~reuse_logits:(call.reuse_logits : bool)]
  in
  show `Private;
  [%expect {| (fused (reuse_logits true)) |}];
  show `Return;
  [%expect {| (fused (reuse_logits false)) |}];
  show `View;
  [%expect {| (fused (reuse_logits false)) |}];
  show `Column;
  [%expect {| (fused (reuse_logits false)) |}];
  show `Tangent;
  [%expect {| (fused (reuse_logits false)) |}];
  show `Read_later;
  [%expect {| (fused (reuse_logits false)) |}];
  show `Other_column;
  [%expect {| (fused (reuse_logits false)) |}];
  show `Replay;
  [%expect {| (fused (reuse_logits false)) |}]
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

let%expect_test "retaining two tiles requires a private grouped projection" =
  let show ?(groups = 2) ?(returned = false) ?(shared = false) ~classes () =
    let dims = [: groups; 3; classes :] in
    let in_tree_def = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
    let vector = [: groups; 1; classes :] in
    let cap x = Value.For_backend.soft_cap x ~limit:15. ~part:`Value in
    let indices =
      Tensor.indices (Iarray.init (groups * 3) ~f:Fn.id)
      |> Tensor.reshape ~dims:[: groups; 3; 1 :]
      |> Value.of_tensor
    in
    let loss x =
      let values = Value.cast (cap x) Float32 in
      let prior = Value.broadcast (Value.scalar_like values 1.) ~dims:vector in
      Value.add values (Value.broadcast prior ~dims)
      |> Value.log_softmax ~dim:(-1)
      |> Value.take_along_axis ~dim:2 ~indices
      |> Value.sum
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let left = Value.broadcast (Value.scalar_like x 1.) ~dims:[: groups; 3; 3 :] in
        let projected = Value.matmul left x in
        let bias =
          match shared with
          | true -> Value.broadcast (Value.scalar_like x 0.375) ~dims:vector
          | false -> Value.gather x ~dim:1 ~indices:(Value.indices [: 0 :])
        in
        let raw = Value.add projected (Value.broadcast bias ~dims) in
        let gate = Value.slice raw ~dim:2 ~start:(classes - 1) ~stop:classes in
        let target = Value.take_along_axis raw ~dim:2 ~indices in
        let upstream =
          Value.sum (Value.cast (Value.sub (cap gate) (cap target)) Float32)
        in
        let value, pullback = vjp' ~primal:raw ~f:loss in
        let gradient = pullback upstream in
        let value = if returned then raw else value in
        ~value, ~gradient)
    in
    let ~before:_, ~call, ~after:_ = Option.value_exn (plan expr) in
    let pre_bias = Option.map call.pre_bias ~f:Expr.Atom.dims in
    let alias = call.reuse_logits in
    print_s [%message (alias : bool) (pre_bias : int iarray option)]
  in
  show ~classes:6144 ();
  [%expect {| ((alias false) (pre_bias ((2 1 6144)))) |}];
  show ~classes:8192 ();
  [%expect {| ((alias false) (pre_bias ((2 1 8192)))) |}];
  show ~classes:8193 ();
  [%expect {| ((alias true) (pre_bias ())) |}];
  show ~classes:6144 ~returned:true ();
  [%expect {| ((alias false) (pre_bias ())) |}];
  show ~classes:6144 ~shared:true ();
  [%expect {| ((alias true) (pre_bias ())) |}];
  show ~classes:6144 ~groups:1 ();
  [%expect {| ((alias true) (pre_bias ())) |}]
;;
