open! Core

type t =
  | Const of int
  | Var of string
  | Add of t * t
  | Sub of t * t
  | Mul of t * t
  | Div of t * t
  | Mod of t * t
[@@deriving sexp_of]

let var name = Var name
let const n = Const n

let rec eval t ~bindings =
  let get t = eval t ~bindings in
  let invalid () = raise_s [%message "Invalid dimension arithmetic" (t : t)] in
  match t with
  | Const n -> if n < 0 then invalid () else n
  | Var name ->
    (match Hashtbl.find bindings name with
     | Some n -> n
     | None -> raise_s [%message "Unbound dimension" (name : string)])
  | Add (x, y) ->
    let x, y = get x, get y in
    if x > Int.max_value - y then invalid () else x + y
  | Sub (x, y) ->
    let x, y = get x, get y in
    if x < y then invalid () else x - y
  | Mul (x, y) ->
    let x, y = get x, get y in
    if y <> 0 && x > Int.max_value / y then invalid () else x * y
  | Div (x, y) ->
    let x, y = get x, get y in
    if y = 0 then invalid () else x / y
  | Mod (x, y) ->
    let x, y = get x, get y in
    if y = 0 then invalid () else x % y
;;
