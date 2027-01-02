open! Core
open! Fox_core

(* Unit tests for [Op.infer_shape]: the single source of truth for shape/type checking
   that both backends rely on. *)

let infer op = Op.infer_shape op |> [%sexp_of: Shape.t Or_error.t] |> print_s
let f dims : Shape.t = { dims; type_ = T Float }
let b dims : Shape.t = { dims; type_ = T Bool }
let ids dims : Shape.t = { dims; type_ = T Int64 }

let reject op =
  match Op.infer_shape op with
  | Error _ -> ()
  | Ok shape ->
    raise_s [%message "invalid shape accepted" (op : Shape.t Op.t) (shape : Shape.t)]
;;

let%expect_test "sum: reduction-dim bounds (regression: bounds check was a no-op)" =
  (* Out-of-bounds positive and negative reduction dims must be rejected, not silently
     treated as no-ops. *)
  infer (Sum { value = f [: 3 :]; dims = `Just [ 5 ]; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_dims: dims out of bounds"
      (op
       (Sum (value ((dims (3)) (type_ Float))) (dims (Just (5)))
        (keep_dims false)))))
    |}];
  infer (Sum { value = f [: 3 :]; dims = `Just [ -5 ]; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_dims: dims out of bounds"
      (op
       (Sum (value ((dims (3)) (type_ Float))) (dims (Just (-5)))
        (keep_dims false)))))
    |}];
  infer (Sum { value = f [: 2; 2 :]; dims = `Just [ 2 ]; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_dims: dims out of bounds"
      (op
       (Sum (value ((dims (2 2)) (type_ Float))) (dims (Just (2)))
        (keep_dims false)))))
    |}];
  (* In-bounds dims (incl. valid negatives) still work. *)
  infer (Sum { value = f [: 2; 3 :]; dims = `Just [ 1 ]; keep_dims = false });
  [%expect {| (Ok ((dims (2)) (type_ Float))) |}];
  infer (Sum { value = f [: 2; 3 :]; dims = `Just [ -1 ]; keep_dims = false });
  [%expect {| (Ok ((dims (2)) (type_ Float))) |}]
;;

let%expect_test "sum: dims, keep_dims, duplicates" =
  infer (Sum { value = f [: 2; 3 :]; dims = `Just [ 0; 1 ]; keep_dims = false });
  [%expect {| (Ok ((dims ()) (type_ Float))) |}];
  infer (Sum { value = f [: 2; 3 :]; dims = `Just [ 0; 1 ]; keep_dims = true });
  [%expect {| (Ok ((dims (1 1)) (type_ Float))) |}];
  (* Duplicate reduction dims are rejected. *)
  infer (Sum { value = f [: 2; 3 :]; dims = `Just [ 0; 0 ]; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_dims: Sum: duplicate reduction dimension"
      (op
       (Sum (value ((dims (2 3)) (type_ Float))) (dims (Just (0 0)))
        (keep_dims false)))))
    |}];
  (* Sign-aliased duplicates (same axis written positive and negative) are duplicates
     too - the dedup runs after negative-index normalization. *)
  infer (Sum { value = f [: 2; 3; 4 :]; dims = `Just [ 0; -3 ]; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_dims: Sum: duplicate reduction dimension"
      (op
       (Sum (value ((dims (2 3 4)) (type_ Float))) (dims (Just (0 -3)))
        (keep_dims false)))))
    |}];
  (* A distinct positive/negative mix is fine. *)
  infer (Sum { value = f [: 2; 3; 4 :]; dims = `Just [ 0; -1 ]; keep_dims = false });
  [%expect {| (Ok ((dims (3)) (type_ Float))) |}];
  infer (Sum { value = f [: 2; 3 :]; dims = `All; keep_dims = false });
  [%expect {| (Ok ((dims ()) (type_ Float))) |}];
  (* Sum of a bool tensor is unsupported. *)
  infer (Sum { value = b [: 3 :]; dims = `All; keep_dims = false });
  [%expect
    {|
    (Error
     ("infer_shape: Sum: Bool not supported"
      (op (Sum (value ((dims (3)) (type_ Bool))) (dims All) (keep_dims false)))))
    |}]
;;

let%expect_test "select and extrema shape inference" =
  let dims = [: 2; 3 :] in
  infer (Select { mask = b [::]; on_true = b dims; on_false = b dims });
  [%expect {| (Ok ((dims (2 3)) (type_ Bool))) |}];
  infer (Select { mask = b dims; on_true = f dims; on_false = f dims });
  [%expect {| (Ok ((dims (2 3)) (type_ Float))) |}];
  infer (Max { value = f dims; dims = `Just [ -1 ]; keep_dims = true });
  [%expect {| (Ok ((dims (2 1)) (type_ Float))) |}];
  infer (Min { value = f dims; dims = `All; keep_dims = false });
  [%expect {| (Ok ((dims ()) (type_ Float))) |}]
;;

let%test_unit "select and extrema reject invalid types and dimensions" =
  let dims = [: 2; 3 :] in
  List.iter
    [ Op.Select { mask = f dims; on_true = f dims; on_false = f dims }
    ; Select { mask = b [: 3 :]; on_true = f dims; on_false = f dims }
    ; Select { mask = b dims; on_true = f dims; on_false = b dims }
    ; Select { mask = b dims; on_true = f dims; on_false = f [::] }
    ; Binary (Maximum, f dims, f [: 3 :])
    ; Binary (Minimum, b dims, b dims)
    ; Max { value = f dims; dims = `Just [ 1; -1 ]; keep_dims = false }
    ; Min { value = f dims; dims = `Just [ -3 ]; keep_dims = true }
    ; Min { value = b dims; dims = `All; keep_dims = true }
    ]
    ~f:reject
;;

let%expect_test "broadcast: rank padding and dim stretching" =
  infer (Broadcast { value = f [: 3 :]; dims = [: 2; 3 :] });
  [%expect {| (Ok ((dims (2 3)) (type_ Float))) |}];
  infer (Broadcast { value = f [: 1 :]; dims = [: 2; 3 :] });
  [%expect {| (Ok ((dims (2 3)) (type_ Float))) |}];
  infer (Broadcast { value = f [: 1; 3 :]; dims = [: 2; 3 :] });
  [%expect {| (Ok ((dims (2 3)) (type_ Float))) |}];
  (* A non-1, non-equal dim cannot be stretched. *)
  infer (Broadcast { value = f [: 2 :]; dims = [: 2; 3 :] });
  [%expect
    {|
    (Error
     ("infer_dims: can't broadcast"
      (op (Broadcast (value ((dims (2)) (type_ Float))) (dims (2 3))))))
    |}];
  (* Cannot broadcast to a smaller rank. *)
  infer (Broadcast { value = f [: 2; 3 :]; dims = [: 3 :] });
  [%expect
    {|
    (Error
     ("infer_dims: can't broadcast to a larger rank"
      (op (Broadcast (value ((dims (2 3)) (type_ Float))) (dims (3))))))
    |}];
  infer (Broadcast { value = f [: 3 :]; dims = [: 0; 3 :] });
  [%expect {| (Ok ((dims (0 3)) (type_ Float))) |}];
  infer (Broadcast { value = f [: 1; 3 :]; dims = [: 0; 3 :] });
  [%expect {| (Ok ((dims (0 3)) (type_ Float))) |}];
  infer (Broadcast { value = f [: 3 :]; dims = [: -1; 3 :] });
  [%expect
    {|
    (Error
     ("infer_dims: dims must be nonnegative"
      (op (Broadcast (value ((dims (3)) (type_ Float))) (dims (-1 3))))))
    |}]
;;

let%expect_test "reshape: explicit and inferred (-1) dims" =
  infer (Reshape { value = f [: 2; 3 :]; dims = [: 6 :] });
  [%expect {| (Ok ((dims (6)) (type_ Float))) |}];
  infer (Reshape { value = f [: 2; 3 :]; dims = [: -1 :] });
  [%expect {| (Ok ((dims (6)) (type_ Float))) |}];
  infer (Reshape { value = f [: 2; 3 :]; dims = [: -1; 2 :] });
  [%expect {| (Ok ((dims (3 2)) (type_ Float))) |}];
  (* More than one -1 is ambiguous. *)
  infer (Reshape { value = f [: 2; 3 :]; dims = [: -1; -1 :] });
  [%expect
    {|
    (Error
     ("infer_dims: more than one -1 in dims"
      (op (Reshape (value ((dims (2 3)) (type_ Float))) (dims (-1 -1))))))
    |}];
  (* Element count must match. *)
  infer (Reshape { value = f [: 2; 3 :]; dims = [: 4 :] });
  [%expect
    {|
    (Error
     ("infer_dims: can't reshape"
      (op (Reshape (value ((dims (2 3)) (type_ Float))) (dims (4))))))
    |}];
  (* -1 with no integer solution. *)
  infer (Reshape { value = f [: 2; 3 :]; dims = [: -1; 4 :] });
  [%expect
    {|
    (Error
     ("infer_dims: no valid implicit dimension"
      (op (Reshape (value ((dims (2 3)) (type_ Float))) (dims (-1 4))))))
    |}]
;;

let%expect_test "indexing: shape inference and bounds" =
  let matrix = f [: 2; 3 :] in
  let slice ~dim ~start ~stop = infer (Slice { value = matrix; dim; start; stop }) in
  slice ~dim:(-1) ~start:1 ~stop:3;
  [%expect {| (Ok ((dims (2 2)) (type_ Float))) |}];
  slice ~dim:0 ~start:2 ~stop:2;
  [%expect {| (Ok ((dims (0 3)) (type_ Float))) |}];
  infer (Concat { values = [ matrix; f [: 2; 1 :]; matrix ]; dim = -1 });
  [%expect {| (Ok ((dims (2 7)) (type_ Float))) |}];
  infer (Gather { value = b [: 2; 3; 4 :]; dim = 1; indices = ids [: 2 :] });
  [%expect {| (Ok ((dims (2 2 4)) (type_ Bool))) |}];
  infer (Scatter_add { value = matrix; dim = 0; indices = ids [: 2 :]; size = 4 });
  [%expect {| (Ok ((dims (4 3)) (type_ Float))) |}];
  slice ~dim:2 ~start:0 ~stop:1;
  [%expect {| (Error ("dimension out of bounds" (dim 2) (dims (2 3)))) |}];
  slice ~dim:(-3) ~start:0 ~stop:1;
  [%expect {| (Error ("dimension out of bounds" (dim -3) (dims (2 3)))) |}];
  slice ~dim:1 ~start:(-1) ~stop:1;
  [%expect
    {|
    (Error
     ("infer_shape: Slice: invalid interval"
      (op
       (Slice (value ((dims (2 3)) (type_ Float))) (dim 1) (start -1) (stop 1)))))
    |}];
  slice ~dim:1 ~start:2 ~stop:1;
  [%expect
    {|
    (Error
     ("infer_shape: Slice: invalid interval"
      (op
       (Slice (value ((dims (2 3)) (type_ Float))) (dim 1) (start 2) (stop 1)))))
    |}];
  slice ~dim:1 ~start:0 ~stop:4;
  [%expect
    {|
    (Error
     ("infer_shape: Slice: invalid interval"
      (op
       (Slice (value ((dims (2 3)) (type_ Float))) (dim 1) (start 0) (stop 4)))))
    |}];
  let concat other = infer (Concat { values = [ matrix; other ]; dim = 1 }) in
  concat (f [: 2 :]);
  [%expect
    {|
    (Error
     ("infer_shape: Concat: incompatible shapes"
      (op
       (Concat (values (((dims (2 3)) (type_ Float)) ((dims (2)) (type_ Float))))
        (dim 1)))))
    |}];
  concat (f [: 3; 3 :]);
  [%expect
    {|
    (Error
     ("infer_shape: Concat: incompatible shapes"
      (op
       (Concat
        (values (((dims (2 3)) (type_ Float)) ((dims (3 3)) (type_ Float))))
        (dim 1)))))
    |}];
  concat (b [: 2; 3 :]);
  [%expect
    {|
    (Error
     ("infer_shape: Concat: incompatible shapes"
      (op
       (Concat
        (values (((dims (2 3)) (type_ Float)) ((dims (2 3)) (type_ Bool))))
        (dim 1)))))
    |}]
;;

let%expect_test "gather and scatter-add replace matching spans of dimensions" =
  let indices = ids [: 5; 6 :] in
  infer (Gather { value = f [: 2; 3; 4 :]; dim = -2; indices });
  [%expect {| (Ok ((dims (2 5 6 4)) (type_ Float))) |}];
  infer (Scatter_add { value = f [: 2; 5; 6; 4 :]; dim = -2; indices; size = 3 });
  [%expect {| (Ok ((dims (2 3 4)) (type_ Float))) |}];
  infer (Gather { value = ids [: 3 :]; dim = 0; indices = ids [::] });
  [%expect {| (Ok ((dims ()) (type_ Int64))) |}];
  infer (Scatter_add { value = f [::]; dim = -1; indices = ids [::]; size = 3 });
  [%expect {| (Ok ((dims (3)) (type_ Float))) |}];
  let indices = ids [: 0; 5 :] in
  infer (Gather { value = f [: 2; 0; 3 :]; dim = 1; indices });
  [%expect {| (Ok ((dims (2 0 5 3)) (type_ Float))) |}];
  infer (Scatter_add { value = f [: 2; 0; 5; 3 :]; dim = 1; indices; size = 0 });
  [%expect {| (Ok ((dims (2 0 3)) (type_ Float))) |}]
;;

let%test_unit "indexing rejects invalid axes, mismatched updates and non-integer indices" =
  let value = f [: 2; 3 :] in
  let indices = ids [: 2; 3 :] in
  List.iter
    [ Op.Gather { value = f [::]; dim = 0; indices }
    ; Gather { value; dim = 0; indices = f [::] }
    ; Gather { value; dim = 1; indices = b [: 2 :] }
    ; Gather { value = f [: 0 :]; dim = 0; indices = ids [::] }
    ; Scatter_add { value; dim = 0; indices = f [: 2 :]; size = 2 }
    ; Scatter_add { value; dim = 0; indices = ids [: 3; 2 :]; size = 1 }
    ; Scatter_add { value = f [: 6 :]; dim = 0; indices; size = 1 }
    ; Scatter_add { value; dim = -2; indices; size = 1 }
    ; Scatter_add { value; dim = 0; indices; size = -1 }
    ; Scatter_add { value; dim = 0; indices; size = 0 }
    ]
    ~f:reject
;;

let%test_unit "gather and its transpose report the same exclusive index bound" =
  let value = f [: 2; 7; 4 :] in
  let indices = ids [: 5; 6 :] in
  let gather = Op.Gather { value; dim = -2; indices } in
  let updates = Op.infer_shape_exn gather in
  let scatter = Op.Scatter_add { value = updates; dim = -2; indices; size = 7 } in
  let bound op = Op.index_bound op ~dims:Shape.dims in
  [%test_eq: (Shape.t * int) option] (bound gather) (Some (indices, 7));
  [%test_eq: (Shape.t * int) option] (bound scatter) (bound gather);
  [%test_eq: (Shape.t * int) option] (bound (Transpose value)) None
;;

let%test_unit "integer operations still reject masks, mixed types and floating-point \
               operations"
  =
  let value = ids [: 2; 2 :] in
  List.iter
    [ Op.Unary (Exp, value)
    ; Binary (Div, value, value)
    ; Binary (Add, value, f [: 2; 2 :])
    ; Matmul { lhs = value; rhs = value; precision = `Default; out_type = None }
    ; Select { mask = value; on_true = value; on_false = value }
    ; Argmax { value = ids [: 2; 0 :]; dim = 1; keep_dims = false }
    ; Take_along_axis { value; dim = 1; indices = ids [: 1; 2 :] }
    ; Scatter_add_along_axis { value = f [: 2; 2 :]; dim = 1; indices = value; size = -1 }
    ; Scatter_add { value; dim = 0; indices = ids [: 2 :]; size = 2 }
    ]
    ~f:reject
;;

let%expect_test "matmul: rank and contraction-dim checks" =
  let check lhs rhs =
    infer (Matmul { lhs; rhs; precision = `Default; out_type = None })
  in
  check (f [: 2; 3 :]) (f [: 3; 4 :]);
  [%expect {| (Ok ((dims (2 4)) (type_ Float))) |}];
  check (f [: 2; 3 :]) (f [: 3 :]);
  [%expect {| (Ok ((dims (2)) (type_ Float))) |}];
  (* Contraction dim mismatch. *)
  check (f [: 2; 3 :]) (f [: 4 :]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: dims mismatch"
      (op
       (Matmul (lhs ((dims (2 3)) (type_ Float)))
        (rhs ((dims (4)) (type_ Float))) (precision Default)))))
    |}];
  check (f [: 2; 3 :]) (f [: 4; 5 :]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: dims mismatch"
      (op
       (Matmul (lhs ((dims (2 3)) (type_ Float)))
        (rhs ((dims (4 5)) (type_ Float))) (precision Default)))))
    |}];
  check (f [: 3 :]) (f [: 3 :]);
  [%expect {| (Ok ((dims ()) (type_ Float))) |}];
  check (f [: 3 :]) (f [: 3; 4 :]);
  [%expect {| (Ok ((dims (4)) (type_ Float))) |}];
  check (f [: 2; 3; 4 :]) (f [: 4; 5 :]);
  [%expect {| (Ok ((dims (2 3 5)) (type_ Float))) |}];
  check (f [: 2; 3; 4 :]) (f [: 4 :]);
  [%expect {| (Ok ((dims (2 3)) (type_ Float))) |}];
  check (f [: 3 :]) (f [: 2; 3; 4 :]);
  [%expect {| (Ok ((dims (2 4)) (type_ Float))) |}];
  check (f [: 2; 1; 3; 4 :]) (f [: 1; 5; 4; 6 :]);
  [%expect {| (Ok ((dims (2 5 3 6)) (type_ Float))) |}];
  check (f [: 2; 5; 3; 4 :]) (f [: 5; 4; 6 :]);
  [%expect {| (Ok ((dims (2 5 3 6)) (type_ Float))) |}];
  check (f [::]) (f [: 3 :]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: scalar operand"
      (op
       (Matmul (lhs ((dims ()) (type_ Float))) (rhs ((dims (3)) (type_ Float)))
        (precision Default)))))
    |}];
  check (f [: 3 :]) (f [::]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: scalar operand"
      (op
       (Matmul (lhs ((dims (3)) (type_ Float))) (rhs ((dims ()) (type_ Float)))
        (precision Default)))))
    |}];
  check (f [: 2; 3; 4 :]) (f [: 2; 1; 5 :]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: dims mismatch"
      (op
       (Matmul (lhs ((dims (2 3 4)) (type_ Float)))
        (rhs ((dims (2 1 5)) (type_ Float))) (precision Default)))))
    |}];
  check (f [: 2; 5; 3; 4 :]) (f [: 2; 4; 6 :]);
  [%expect
    {|
    (Error
     ("infer_dims: Matmul: incompatible batch dimensions"
      (op
       (Matmul (lhs ((dims (2 5 3 4)) (type_ Float)))
        (rhs ((dims (2 4 6)) (type_ Float))) (precision Default)))))
    |}];
  (* Bool operands are unsupported. *)
  check (b [: 2; 3 :]) (f [: 3; 4 :]);
  [%expect
    {|
    (Error
     ("infer_shape: Matmul: type mismatch"
      (op
       (Matmul (lhs ((dims (2 3)) (type_ Bool)))
        (rhs ((dims (3 4)) (type_ Float))) (precision Default)))))
    |}]
;;

let%expect_test "transpose: swaps the final two axes" =
  infer (Transpose (f [: 2; 3 :]));
  [%expect {| (Ok ((dims (3 2)) (type_ Float))) |}];
  infer (Transpose (f [: 3 :]));
  [%expect
    {|
    (Error
     ("infer_dims: Transpose: unsupported transpose dimensions"
      (op (Transpose ((dims (3)) (type_ Float))))))
    |}];
  infer (Transpose (f [::]));
  [%expect
    {|
    (Error
     ("infer_dims: Transpose: unsupported transpose dimensions"
      (op (Transpose ((dims ()) (type_ Float))))))
    |}];
  infer (Transpose (f [: 2; 3; 4 :]));
  [%expect {| (Ok ((dims (2 4 3)) (type_ Float))) |}]
;;

let%expect_test "permute: axes must be a permutation of the input axes" =
  infer (Permute { value = b [: 2; 3; 4 :]; axes = [: 1; 2; 0 :] });
  [%expect {| (Ok ((dims (3 4 2)) (type_ Bool))) |}];
  infer (Permute { value = f [::]; axes = [::] });
  [%expect {| (Ok ((dims ()) (type_ Float))) |}];
  infer (Permute { value = f [: 2; 3 :]; axes = [: 1 :] });
  [%expect
    {|
    (Error
     ("infer_dims: Permute: invalid permutation"
      (op (Permute (value ((dims (2 3)) (type_ Float))) (axes (1))))))
    |}];
  infer (Permute { value = f [: 2; 3 :]; axes = [: 1; 1 :] });
  [%expect
    {|
    (Error
     ("infer_dims: Permute: invalid permutation"
      (op (Permute (value ((dims (2 3)) (type_ Float))) (axes (1 1))))))
    |}];
  infer (Permute { value = f [: 2; 3 :]; axes = [: 2; 0 :] });
  [%expect
    {|
    (Error
     ("infer_dims: Permute: invalid permutation"
      (op (Permute (value ((dims (2 3)) (type_ Float))) (axes (2 0))))))
    |}];
  infer (Permute { value = f [: 2; 3 :]; axes = [: 0; -1 :] });
  [%expect
    {|
    (Error
     ("infer_dims: Permute: invalid permutation"
      (op (Permute (value ((dims (2 3)) (type_ Float))) (axes (0 -1))))))
    |}]
;;

let%expect_test "elementwise: rank-0, dim agreement, and bool typing" =
  infer (Unary (Sin, f [::]));
  [%expect {| (Ok ((dims ()) (type_ Float))) |}];
  infer (Unary (Neg, b [: 2 :]));
  [%expect
    {|
    (Error
     ("infer_shape: Unary: Bool not supported"
      (op (Unary Neg ((dims (2)) (type_ Bool))))))
    |}];
  infer (Binary (Add, f [: 2 :], f [: 3 :]));
  [%expect
    {|
    (Error
     ("infer_dims: dims mismatch"
      (op (Binary Add ((dims (2)) (type_ Float)) ((dims (3)) (type_ Float))))))
    |}];
  (* Comparisons produce bool; eq supports bool operands but gt/lt do not. *)
  infer (Binary (Gt, f [: 2 :], f [: 2 :]));
  [%expect {| (Ok ((dims (2)) (type_ Bool))) |}];
  infer (Binary (Eq, b [: 2 :], b [: 2 :]));
  [%expect {| (Ok ((dims (2)) (type_ Bool))) |}];
  infer (Binary (Gt, b [: 2 :], b [: 2 :]));
  [%expect
    {|
    (Error
     ("infer_shape: Binary: type mismatch"
      (op (Binary Gt ((dims (2)) (type_ Bool)) ((dims (2)) (type_ Bool))))))
    |}];
  infer (Binary (Add, f [: 2 :], b [: 2 :]));
  [%expect
    {|
    (Error
     ("infer_shape: Binary: type mismatch"
      (op (Binary Add ((dims (2)) (type_ Float)) ((dims (2)) (type_ Bool))))))
    |}]
;;

let%expect_test "float-only reductions reject empty integer tensors before tracing" =
  let open Expect_test_helpers_core in
  let input = Value.indices [::] in
  let expr =
    build_expr
      (module Value)
      (module Value)
      ~in_tree_def:(Value.tree_of_t input |> Value_tree.to_def)
      ~f:(fun x ->
        require_does_raise (fun () -> Value.softmax x ~dim:0);
        [%expect {| (Invalid_argument "Expected a floating-point tensor") |}];
        require_does_raise (fun () -> Value.mean x);
        [%expect {| (Invalid_argument "Expected a floating-point tensor") |}];
        require_does_raise (fun () -> Value.var x);
        [%expect {| (Invalid_argument "Expected a floating-point tensor") |}];
        require_does_raise (fun () -> Value.std x);
        [%expect {| (Invalid_argument "Expected a floating-point tensor") |}];
        x)
  in
  print_s [%message "" ~equations:(List.length expr.equations : int)];
  [%expect {| (equations 0) |}]
;;
