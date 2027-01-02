open! Core
open! Fox_core
open! Base_quickcheck

type operation =
  | Carry
  | Shared
  | Duplicate
  | Mix
  | Swap
[@@deriving sexp_of, quickcheck]

type layer =
  { operation : operation
  ; policy : [ `Recompute | `Save_products ]
  }
[@@deriving sexp_of, quickcheck]

type program = layer list [@@deriving sexp_of]

let quickcheck_generator_program =
  Generator.bind (Generator.int_inclusive 1 3) ~f:(fun length ->
    Generator.list_with_length ~length quickcheck_generator_layer)
;;

let quickcheck_observer_program = [%quickcheck.observer: layer list]

let quickcheck_shrinker_program =
  Shrinker.filter [%quickcheck.shrinker: layer list] ~f:(Fn.non List.is_empty)
;;

(* Entries are half-integers in [-1, 1]. With at most three layers the primals,
   derivatives and inner products are all exactly representable in Float. *)
type matrix = int list [@@deriving sexp_of]

let quickcheck_generator_matrix =
  Generator.list_with_length ~length:4 (Generator.int_inclusive (-2) 2)
;;

let quickcheck_observer_matrix = [%quickcheck.observer: int list]

let quickcheck_shrinker_matrix =
  let entry =
    Shrinker.create (fun n ->
      if n = 0 then Sequence.empty else Sequence.singleton (n / 2))
  in
  Shrinker.filter (Shrinker.list entry) ~f:(fun xs -> List.length xs = 4)
;;

type t =
  { program : program
  ; x : matrix
  ; direction : matrix
  ; left_seed : matrix
  ; right_seed : matrix
  }
[@@deriving sexp_of, quickcheck]

let%fox block
  ~(operation : (operation[@static]))
  ~(left : (Value.t[@shape [ 2; 2 ]]))
  ~(right : (Value.t[@shape [ 2; 2 ]]))
  : left:(Value.t[@shape [ 2; 2 ]]) * right:(Value.t[@shape [ 2; 2 ]])
  =
  let product () = Value.scale (Value.matmul left right) 0.5 in
  match operation with
  | Carry -> ~left, ~right:(Value.mul left right)
  | Shared ->
    let y = product () in
    ~left:y, ~right:(Value.mul y right)
  | Duplicate ->
    let y = Value.mul left right in
    ~left:y, ~right:y
  | Mix -> ~left:(Value.transpose (product ())), ~right:(Value.mul left right)
  | Swap -> ~left:right, ~right:left
;;

let%fox model
  ~(program : (program[@static]))
  ~(checkpoint : (bool[@static]))
  (x : (Value.t[@shape [ 2; 2 ]]))
  : left:(Value.t[@shape [ 2; 2 ]]) * right:(Value.t[@shape [ 2; 2 ]])
  =
  List.fold
    program
    ~init:(~left:x, ~right:(Value.transpose x))
    ~f:(fun (~left, ~right) { operation; policy } ->
      let f = block ~operation in
      let f = if checkpoint then Fox.remat ~policy f else f in
      (f [@fox]) ~left ~right)
;;

let entries m = List.map m ~f:(fun x -> Float.of_int x *. 0.5)

let matrix m =
  Tensor.of_list Float (entries m) |> Tensor.reshape ~dims:[: 2; 2 :] |> Value.of_tensor
;;

let read x =
  let t = Value.to_tensor_exn x in
  List.init 4 ~f:(fun i -> Tensor.get_exn Float t [: i / 2; i % 2 :])
;;

let flatten (~left, ~right) = read left @ read right

type result =
  { primal : float list
  ; tangent : float list
  ; cotangent : float list
  }
[@@deriving equal, sexp_of]

(* A nested checkpoint continues its outer scope. Test per-layer scopes separately so the
   generated policies also apply to the products consumed inside each block. *)
type strategy =
  | Plain
  | Per_layer
  | Nested of [ `Recompute | `Save_products ]
[@@deriving sexp_of]

let run ~strategy { program; x; direction; left_seed; right_seed } =
  eval ~f:(fun () ->
    let f =
      match strategy with
      | Plain -> model ~program ~checkpoint:false
      | Per_layer -> model ~program ~checkpoint:true
      | Nested policy -> Fox.remat ~policy (model ~program ~checkpoint:true)
    in
    let x = matrix x in
    let ~value, ~tangent = (Fox.jvp f [@fox]) x ~tangents:(matrix direction) in
    let ~value:reverse, ~cotangent =
      (Fox.vjp f [@fox])
        x
        ~cotangents:(~left:(matrix left_seed), ~right:(matrix right_seed))
    in
    let primal = flatten value in
    if not ([%equal: float list] primal (flatten reverse))
    then
      raise_s
        [%message
          "JVP and VJP disagree on the primal"
            (primal : float list)
            ~reverse:(flatten reverse : float list)];
    { primal; tangent = flatten tangent; cotangent = read cotangent })
;;

let dot ~left ~right =
  List.fold2_exn left right ~init:0. ~f:(fun sum x y -> sum +. (x *. y))
;;

let%test_unit "nested remat preserves multi-output derivatives and their adjoint identity"
  =
  Quickcheck.test
    quickcheck_generator
    ~seed:(`Deterministic "nested-remat")
    ~trials:64
    ~shrinker:quickcheck_shrinker
    ~sexp_of:sexp_of_t
    ~f:(fun sample ->
      let plain = run ~strategy:Plain sample in
      List.iter
        [ Per_layer; Nested `Recompute; Nested `Save_products ]
        ~f:(fun strategy ->
          let actual = run ~strategy sample in
          if not (equal_result plain actual)
          then
            raise_s
              [%message
                "Rematerialization changed the result"
                  (strategy : strategy)
                  (plain : result)
                  (actual : result)]);
      let seeds = entries sample.left_seed @ entries sample.right_seed in
      let forward = dot ~left:plain.tangent ~right:seeds in
      let reverse = dot ~left:(entries sample.direction) ~right:plain.cotangent in
      if not (Float.equal forward reverse)
      then
        raise_s
          [%message
            "The pullback is not adjoint to the JVP" (forward : float) (reverse : float)])
;;
