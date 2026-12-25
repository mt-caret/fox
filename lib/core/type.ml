open! Core

type _ t =
  | Float : float t
  | Bool : bool t
  | Int64 : int64 t

let rank (type a) (t : a t) =
  match t with
  | Float -> 0
  | Bool -> 1
  | Int64 -> 2
;;

let sexp_of_t (type a) _sexp_of_a (t : a t) =
  [%sexp_of: [ `Float | `Bool | `Int64 ]]
    (match t with
     | Float -> `Float
     | Bool -> `Bool
     | Int64 -> `Int64)
;;

let bool = Type_equal.Id.create ~name:"Bool" [%sexp_of: bool]
let float = Type_equal.Id.create ~name:"Float" [%sexp_of: float]
let int64 = Type_equal.Id.create ~name:"Int64" [%sexp_of: int64]

let type_equal_id (type a) (t : a t) : a Type_equal.Id.t =
  match t with
  | Bool -> bool
  | Float -> float
  | Int64 -> int64
;;

module Packed = struct
  type 'a typed = 'a t [@@deriving sexp_of]
  type t = T : 'a typed -> t

  let compare (T t1) (T t2) = compare (rank t1) (rank t2)
  let equal = [%compare.equal: t]
  let hash_fold_t state (T t) = hash_fold_int state (rank t)
  let hash = Hash.of_fold hash_fold_t
  let sexp_of_t (T t) = [%sexp_of: _ typed] t

  let t_of_sexp sexp =
    match [%of_sexp: [ `Float | `Bool | `Int64 ]] sexp with
    | `Float -> T Float
    | `Bool -> T Bool
    | `Int64 -> T Int64
  ;;

  let all = [ T Bool; T Float; T Int64 ]
end
