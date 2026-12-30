open! Core
open! Ox
open! Fox_core

type t =
  { matrices : Model.Matrices.t
  ; embedding : Value.t [@shape [ vocabulary; width ]]
  ; head : Value.t [@shape [ vocabulary; width ]]
  }
[@@deriving fox]

let of_model ({ matrices; auxiliary } : Model.t) =
  { matrices; embedding = auxiliary.embedding; head = auxiliary.head }
;;

let replace ({ matrices = _; auxiliary } : Model.t) { matrices; embedding; head }
  : Model.t
  =
  { matrices; auxiliary = { auxiliary with embedding; head } }
;;

let leaves params = tree_of_t params |> Value_tree.flatten
let%fox snapshot (weights : t) : t = weights

let%fox interpolate
  ~(previous : (Value.t[@shape dims]))
  ~(current : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.add previous (Value.scale (Value.sub current previous) (4. /. 53.))
;;

let%fox restore ~(average : (Value.t[@shape dims])) ~(current : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let norm x = Value.sum (Value.mul x x) |> Value.sqrt in
  let length = norm average in
  let zero = Value.of_float ~type_:Float32 0. in
  let one = Value.of_float ~type_:Float32 1. in
  let cancelled = Value.eq length zero in
  let safe = Value.select ~mask:cancelled ~on_true:one ~on_false:length in
  let scale = Value.div (norm current) safe in
  let scale = Value.broadcast scale ~dims:(Value.dims current) in
  Value.select ~mask:cancelled ~on_true:current ~on_false:(Value.mul average scale)
;;

let%fox update ~(previous : t) ~(current : t) : t =
  List.map2_exn (leaves previous) (leaves current) ~f:(fun previous current ->
    (interpolate [@fox]) ~previous ~current)
  |> Value_tree.unflatten ~def:(Value_tree.to_def (tree_of_t current))
  |> t_of_tree
;;

let%fox table
  ~(average : (Value.t[@shape [ vocabulary; width ]]))
  ~(current : (Value.t[@shape [ vocabulary; width ]]))
  : (Value.t[@shape [ vocabulary; width ]])
  =
  let average = Value.add current (Value.scale (Value.sub average current) 0.65) in
  (restore [@fox]) ~average ~current
;;

let%fox finish ~(average : t) ~(current : t) : t =
  let matrices =
    let tree = Model.Matrices.tree_of_t current.matrices in
    let moving = Model.Matrices.tree_of_t average.matrices in
    List.map2_exn
      (Value_tree.flatten moving)
      (Value_tree.flatten tree)
      ~f:(fun average current -> (restore [@fox]) ~average ~current)
    |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
    |> Model.Matrices.t_of_tree
  in
  { matrices
  ; embedding = (table [@fox]) ~average:average.embedding ~current:current.embedding
  ; head = (table [@fox]) ~average:average.head ~current:current.head
  }
;;

let%expect_test "a late update and norm restoration, including a cancelling average" =
  let interpolate = Fox.jit ~result:`Host interpolate in
  let restore = Fox.jit ~result:`Host restore in
  let scalar x = Value.of_float ~type_:Float32 x in
  let show x = print_s [%sexp (Value.to_tensor_exn x : Tensor.t)] in
  show (interpolate ~previous:(scalar 3.) ~current:(scalar 56.));
  [%expect {| 7 |}];
  show (restore ~average:(scalar (-2.)) ~current:(scalar 5.));
  [%expect {| -5 |}];
  show (restore ~average:(scalar 0.) ~current:(scalar 5.));
  [%expect {| 5 |}]
;;
