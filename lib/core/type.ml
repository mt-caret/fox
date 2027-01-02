open! Core

type _ t =
  | Float : float t
  | Float32 : float32 t
  | Bfloat16 : Bfloat16.t t
  | Bool : bool t
  | Int64 : int64 t

(* Enumeration order is independent of the comparison and hash ranks below. *)
module Tag = struct
  type t =
    [ `Bool
    | `Float
    | `Int64
    | `Float32
    | `Bfloat16
    ]
  [@@deriving enumerate, sexp]
end

let rank (type a) (t : a t) =
  match t with
  | Float -> 0
  | Bool -> 1
  | Int64 -> 2
  | Float32 -> 3
  | Bfloat16 -> 4
;;

let sexp_of_t (type a) _sexp_of_a (t : a t) =
  Tag.sexp_of_t
    (match t with
     | Float -> `Float
     | Float32 -> `Float32
     | Bfloat16 -> `Bfloat16
     | Bool -> `Bool
     | Int64 -> `Int64)
;;

let bfloat16 = Type_equal.Id.create ~name:"Bfloat16" [%sexp_of: Bfloat16.t]
let bool = Type_equal.Id.create ~name:"Bool" [%sexp_of: bool]
let float = Type_equal.Id.create ~name:"Float" [%sexp_of: float]
let float32 = Type_equal.Id.create ~name:"Float32" [%sexp_of: Float32.t]
let int64 = Type_equal.Id.create ~name:"Int64" [%sexp_of: int64]

let type_equal_id (type a) (t : a t) : a Type_equal.Id.t =
  match t with
  | Bool -> bool
  | Float -> float
  | Float32 -> float32
  | Bfloat16 -> bfloat16
  | Int64 -> int64
;;

module Precision = struct
  type t =
    | Float
    | Float32
    | Bfloat16
end

module Packed = struct
  type 'a typed = 'a t [@@deriving sexp_of]
  type t = T : 'a typed -> t

  let compare (T t1) (T t2) = compare (rank t1) (rank t2)
  let equal = [%compare.equal: t]
  let hash_fold_t state (T t) = hash_fold_int state (rank t)
  let hash = Hash.of_fold hash_fold_t
  let sexp_of_t (T t) = [%sexp_of: _ typed] t

  let of_tag : Tag.t -> t = function
    | `Float -> T Float
    | `Float32 -> T Float32
    | `Bfloat16 -> T Bfloat16
    | `Bool -> T Bool
    | `Int64 -> T Int64
  ;;

  let t_of_sexp sexp = of_tag (Tag.t_of_sexp sexp)
  let all = List.map Tag.all ~f:of_tag

  let is_numeric = function
    | T (Float | Float32 | Bfloat16 | Int64) -> true
    | T Bool -> false
  ;;

  let%expect_test "dtype enumeration and comparison have distinct stable orders" =
    let decoded = List.map all ~f:(fun t -> t_of_sexp (sexp_of_t t)) in
    print_s [%sexp (decoded : t list)];
    [%expect {| (Bool Float Int64 Float32 Bfloat16) |}];
    print_s [%sexp (List.sort all ~compare : t list)];
    [%expect {| (Float Bool Int64 Float32 Bfloat16) |}];
    print_s [%sexp (List.filter all ~f:is_numeric : t list)];
    [%expect {| (Float Int64 Float32 Bfloat16) |}]
  ;;

  let is_float = function
    | T (Float | Float32 | Bfloat16) -> true
    | T (Bool | Int64) -> false
  ;;

  let float_exn : t -> Precision.t = function
    | T Float -> Float
    | T Float32 -> Float32
    | T Bfloat16 -> Bfloat16
    | T Bool | T Int64 -> invalid_arg "Expected a floating-point tensor"
  ;;

  type matmul_result =
    [ `Native
    | `Bfloat16
    | `Bfloat16_to_float32
    ]

  let matmul_result ~input ~out_type =
    let output = Option.value out_type ~default:input in
    match input with
    | T (Float | Float32) -> Option.some_if (equal input output) `Native
    | T Bfloat16 ->
      (match output with
       | T Bfloat16 -> Some `Bfloat16
       | T Float32 -> Some `Bfloat16_to_float32
       | T (Float | Bool | Int64) -> None)
    | T (Bool | Int64) -> None
  ;;

  let%expect_test "matmul defaults and supported explicit results" =
    let supported input =
      let default = Option.is_some (matmul_result ~input ~out_type:None) in
      let outputs =
        List.filter all ~f:(fun output ->
          Option.is_some (matmul_result ~input ~out_type:(Some output)))
      in
      print_s [%message (input : t) (default : bool) (outputs : t list)]
    in
    List.iter all ~f:supported;
    [%expect
      {|
      ((input Bool) (default false) (outputs ()))
      ((input Float) (default true) (outputs (Float)))
      ((input Int64) (default false) (outputs ()))
      ((input Float32) (default true) (outputs (Float32)))
      ((input Bfloat16) (default true) (outputs (Float32 Bfloat16)))
      |}]
  ;;

  let matmul_result_exn ~input ~out_type =
    match matmul_result ~input ~out_type with
    | Some result -> result
    | None ->
      raise_s [%message "Invalid matmul precision" (input : t) (out_type : t option)]
  ;;
end
