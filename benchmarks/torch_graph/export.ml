open! Core
open! Ox
open! Fox_core

let%fox loss (x : (Value.t[@shape [ batch; width ]])) : (Value.t[@shape []]) =
  let scores = Value.matmul ~precision:`Highest x (Value.transpose x) in
  Value.sum (Value.mul scores scores)
;;

let expr =
  build_expr
    (module Value)
    (module Value.With_gradient)
    ~f:(fun x -> (Fox.grad_and_value loss [@fox]) x)
    ~in_tree_def:(Value_tree.Def.leaf_of_shape { dims = [: 2; 2 :]; type_ = T Float32 })
;;

let shape dims = `List (Iarray.to_list dims |> List.map ~f:(fun n -> `Int n))
let name var = `String (Expr.Var.name var)

let atom : Value.t Expr.Atom.t -> Yojson.Basic.t = function
  | Var v -> name v
  | Value t -> `Float (Value.to_float_exn t)
;;

let equation ({ var; op } : Value.t Expr.Eq.t) : Yojson.Basic.t =
  let emit kind args = `List (name var :: `String kind :: args) in
  match op with
  | Binary (Add, a, b) -> emit "add" [ atom a; atom b ]
  | Binary (Mul, a, b) -> emit "mul" [ atom a; atom b ]
  | Matmul { lhs; rhs; precision = `Highest; out_type = None } ->
    emit "matmul" [ atom lhs; atom rhs ]
  | Transpose a -> emit "transpose" [ atom a ]
  | Reshape { value; dims } -> emit "reshape" [ atom value; shape dims ]
  | Broadcast { value; dims } -> emit "broadcast" [ atom value; shape dims ]
  | Sum { value; dims = `All; keep_dims = false } -> emit "sum" [ atom value ]
  | _ -> invalid_arg ("Unsupported " ^ Op.to_string op ~f:(fun _ -> "tensor"))
;;

let () =
  let parameters = List.map expr.parameters ~f:name in
  let consts =
    Map.to_alist expr.consts
    |> List.map ~f:(fun (v, t) -> Expr.Var.name v, `Float (Value.to_float_exn t))
  in
  let result = List.map (Nonempty_list.to_list expr.return_vals) ~f:atom in
  let json =
    `Assoc
      [ "parameters", `List parameters
      ; "constants", `Assoc consts
      ; "ops", `List (List.map expr.equations ~f:equation)
      ; "results", `List result
      ]
  in
  print_endline (Yojson.Basic.pretty_to_string json)
;;
