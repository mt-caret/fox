open! Core
open! Ox
open! Fox_core

type piece =
  { dim : int
  ; start : int
  ; stop : int
  ; weight : float
  }

let%fox objective
  ~(pieces : (piece Nonempty_list.t[@static]))
  (x : (Value.t[@shape [ rows; columns ]]))
  : (Value.t[@shape []])
  =
  Nonempty_list.map pieces ~f:(fun { dim; start; stop; weight } ->
    Value.slice x ~dim ~start ~stop |> Value.sum |> fun s -> Value.scale s weight)
  |> Nonempty_list.reduce ~f:Value.add
;;

let gradient pieces =
  let f = objective ~pieces [@fox] in
  fun x -> grad' ~f ~x
;;

let dims = [: 2; 4 :]
let x = Tensor.Typed.ones ~dims |> Value.of_typed_tensor

let compare_gradients pieces =
  let f = gradient pieces in
  let eager = eval ~f:(fun () -> f x) |> Value.to_tensor_exn in
  let jit = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) x |> Value.to_tensor_exn in
  print_s [%message (eager : Tensor.t) (jit : Tensor.t)]
;;

let%expect_test "a split projection rejoins its gradients in column order" =
  let pieces : piece Nonempty_list.t =
    [ { dim = 1; start = 0; stop = 1; weight = 1. }
    ; { dim = 1; start = 1; stop = 2; weight = 2. }
    ; { dim = 1; start = 2; stop = 4; weight = 3. }
    ]
  in
  compare_gradients pieces;
  [%expect {| ((eager ((1 2 3 3) (1 2 3 3))) (jit ((1 2 3 3) (1 2 3 3)))) |}];
  let expr = build_expr' ~in_dims:dims ~f:(gradient pieces) in
  let concatenations =
    List.filter_map expr.equations ~f:(fun { op; var = _ } ->
      match op with
      | Concat { values; dim } ->
        Some (Nonempty_list.map values ~f:(fun atom -> (Expr.Atom.dims atom).:(dim)))
      | _ -> None)
  in
  print_s [%message (concatenations : int Nonempty_list.t list)];
  [%expect {| (concatenations ((1 1 2))) |}];
  (* Reversed and out-of-order disjoint slices also coalesce into one concatenation,
     matching OCaml's right-to-left argument evaluation on split projections. *)
  let check_order pieces =
    compare_gradients pieces;
    let expr = build_expr' ~in_dims:dims ~f:(gradient pieces) in
    let concatenations =
      List.filter_map expr.equations ~f:(fun { op; var = _ } ->
        match op with
        | Concat { values; dim } ->
          Some (Nonempty_list.map values ~f:(fun atom -> (Expr.Atom.dims atom).:(dim)))
        | _ -> None)
    in
    print_s [%message (concatenations : int Nonempty_list.t list)]
  in
  check_order
    [ { dim = 1; start = 2; stop = 4; weight = 3. }
    ; { dim = 1; start = 1; stop = 2; weight = 2. }
    ; { dim = 1; start = 0; stop = 1; weight = 1. }
    ];
  [%expect
    {|
    ((eager ((1 2 3 3) (1 2 3 3))) (jit ((1 2 3 3) (1 2 3 3))))
    (concatenations ((1 1 2)))
    |}];
  check_order
    [ { dim = 1; start = 1; stop = 2; weight = 2. }
    ; { dim = 1; start = 3; stop = 4; weight = 4. }
    ; { dim = 1; start = 0; stop = 1; weight = 1. }
    ];
  [%expect
    {|
    ((eager ((1 2 0 4) (1 2 0 4))) (jit ((1 2 0 4) (1 2 0 4))))
    (concatenations ((1 1 1 1)))
    |}]
;;

let%expect_test "a run can have padding on both sides" =
  compare_gradients
    [ { dim = 1; start = 1; stop = 2; weight = 2. }
    ; { dim = 1; start = 2; stop = 3; weight = 3. }
    ];
  [%expect {| ((eager ((0 2 3 0) (0 2 3 0))) (jit ((0 2 3 0) (0 2 3 0)))) |}]
;;

let%expect_test "overlaps, gaps and mixed axes use the original transpose" =
  compare_gradients
    [ { dim = 1; start = 0; stop = 2; weight = 5. }
    ; { dim = 1; start = 1; stop = 3; weight = 7. }
    ];
  [%expect {| ((eager ((5 12 7 0) (5 12 7 0))) (jit ((5 12 7 0) (5 12 7 0)))) |}];
  compare_gradients
    [ { dim = 0; start = 0; stop = 1; weight = 5. }
    ; { dim = 1; start = 1; stop = 4; weight = 7. }
    ];
  [%expect {| ((eager ((5 12 12 12) (0 7 7 7))) (jit ((5 12 12 12) (0 7 7 7)))) |}];
  compare_gradients
    [ { dim = 1; start = 0; stop = 2; weight = 1e20 }
    ; { dim = 1; start = 0; stop = 2; weight = -1e20 }
    ; { dim = 1; start = 0; stop = 2; weight = 3. }
    ];
  [%expect {| ((eager ((0 0 0 0) (0 0 0 0))) (jit ((0 0 0 0) (0 0 0 0)))) |}]
;;

let%expect_test "a partition still adds positive zero to each negative zero" =
  let f =
    gradient
      [ { dim = 1; start = 0; stop = 2; weight = -0. }
      ; { dim = 1; start = 2; stop = 4; weight = -0. }
      ]
  in
  eval ~f:(fun () ->
    print_s [%sexp (Value.div x (f x) |> Value.to_tensor_exn : Tensor.t)]);
  [%expect {| ((INF INF INF INF) (INF INF INF INF)) |}]
;;
