open! Core

module Typed = struct
  type ('physical_type, 'physical_layout, 'logical_type) mapping =
    | Float : (float, Bigarray.float64_elt, float) mapping
    | Bool : (char, Bigarray.int8_unsigned_elt, bool) mapping
    | Int64 : (int64, Bigarray.int64_elt, int64) mapping

  type _ t =
    | T :
        { bigarray :
            ('physical_type, 'physical_layout, Bigarray.c_layout) Bigarray.Genarray.t
        ; mapping : ('physical_type, 'physical_layout, 'logical_type) mapping
        }
        -> 'logical_type t

  let dims (T { bigarray; mapping = _ }) =
    Iarray.of_array (Bigarray.Genarray.dims bigarray)
  ;;

  let type_ (type a) (T { bigarray = _; mapping } : a t) : a Type.t =
    match mapping with
    | Float -> Float
    | Bool -> Bool
    | Int64 -> Int64
  ;;

  let to_int64_bigarray (T { bigarray; mapping = Int64 } : int64 t)
    : (int64, Bigarray.int64_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let shape t : Shape.t = { dims = dims t; type_ = T (type_ t) }
  let num_dims (T { bigarray; mapping = _ }) = Bigarray.Genarray.num_dims bigarray
  let length t = dims t |> Iarray.fold ~init:1 ~f:( * )

  let char_to_bool = function
    | '\000' -> false
    | '\001' -> true
    | value -> raise_s [%message "Tensor.char_to_bool: bool out of range" (value : char)]
  ;;

  let char_of_bool = function
    | false -> '\000'
    | true -> '\001'
  ;;

  let item (type a) (T { bigarray; mapping } as t : a t) : a =
    match Iarray.length (dims t) with
    | 0 ->
      (match mapping with
       | Float -> Bigarray.Genarray.get bigarray [||]
       | Int64 -> Bigarray.Genarray.get bigarray [||]
       | Bool -> Bigarray.Genarray.get bigarray [||] |> char_to_bool)
    | _ -> raise_s [%message "Tensor.item: dims > 0" ~dims:(dims t : int iarray)]
  ;;

  let get (type a) (T { bigarray; mapping } : a t) index : a =
    let index = Iarray.to_array index in
    match mapping with
    | Float -> Bigarray.Genarray.get bigarray index
    | Int64 -> Bigarray.Genarray.get bigarray index
    | Bool -> Bigarray.Genarray.get bigarray index |> char_to_bool
  ;;

  let set (type a) (T { bigarray; mapping } : a t) index (value : a) =
    let index = Iarray.to_array index in
    match mapping with
    | Float -> Bigarray.Genarray.set bigarray index value
    | Int64 -> Bigarray.Genarray.set bigarray index value
    | Bool -> Bigarray.Genarray.set bigarray index (char_of_bool value)
  ;;

  let fill (type a) (T { bigarray; mapping } : a t) (value : a) =
    match mapping with
    | Float -> Bigarray.Genarray.fill bigarray value
    | Int64 -> Bigarray.Genarray.fill bigarray value
    | Bool -> Bigarray.Genarray.fill bigarray (char_of_bool value)
  ;;

  let left_slice (type a) (T { bigarray; mapping } : a t) ~indices : a t =
    T
      { bigarray = Bigarray.Genarray.slice_left bigarray (Iarray.to_array indices)
      ; mapping
      }
  ;;

  let sexp_of_a (type a) (t : a t) : a -> Sexp.t =
    match type_ t with
    | Float -> [%sexp_of: float]
    | Bool -> [%sexp_of: bool]
    | Int64 -> [%sexp_of: int64]
  ;;

  let rec sexp_of_t : 'a. ('a -> Sexp.t) -> 'a t -> Sexp.t =
    fun sexp_of_a t ->
    match dims t with
    | [::] -> item t |> [%sexp_of: a]
    | [: n :] -> List.init n ~f:(fun i -> get t [: i :]) |> [%sexp_of: a list]
    | dims ->
      let first_dim = dims.:(0) in
      List.init first_dim ~f:(fun i ->
        let t = left_slice t ~indices:[: i :] in
        sexp_of_t sexp_of_a t)
      |> [%sexp_of: Sexp.t list]
  ;;

  let sexp_of_t sexp_of_a t =
    (* [Bigarray.Genarray.slice_left] cannot traverse an empty inner dimension. *)
    let size = length t in
    if size = 0 || size > 30
    then [%sexp { dims : int iarray = dims t }]
    else sexp_of_t sexp_of_a t
  ;;

  include Type_equal.Id.Create1 (struct
      type nonrec 'a t = 'a t [@@deriving sexp_of]

      let name = "Tensor"
    end)

  let create_uninitialized (type a) (type_ : a Type.t) dims : a t =
    match type_ with
    | Float ->
      T
        { bigarray = Bigarray.Genarray.create Bigarray.float64 Bigarray.c_layout dims
        ; mapping = Float
        }
    | Int64 ->
      T
        { bigarray = Bigarray.Genarray.create Bigarray.int64 Bigarray.c_layout dims
        ; mapping = Int64
        }
    | Bool ->
      T
        { bigarray = Bigarray.Genarray.create Bigarray.char Bigarray.c_layout dims
        ; mapping = Bool
        }
  ;;

  let init (type a) (type_ : a Type.t) ~dims ~(f : int iarray -> a) : a t =
    let dims = Iarray.to_array dims in
    match type_ with
    | Float ->
      T
        { bigarray =
            Bigarray.Genarray.init Bigarray.float64 Bigarray.c_layout dims (fun index ->
              f (Iarray.of_array index))
        ; mapping = Float
        }
    | Int64 ->
      T
        { bigarray =
            Bigarray.Genarray.init Bigarray.int64 Bigarray.c_layout dims (fun index ->
              f (Iarray.of_array index))
        ; mapping = Int64
        }
    | Bool ->
      T
        { bigarray =
            Bigarray.Genarray.init Bigarray.char Bigarray.c_layout dims (fun index ->
              f (Iarray.of_array index) |> char_of_bool)
        ; mapping = Bool
        }
  ;;

  let reshape' (type a) (T { bigarray; mapping } : a t) ~dims : a t =
    T { bigarray = Bigarray.reshape bigarray dims; mapping }
  ;;

  (* TODO: it's a bit sad that we duplicate this checking logic with [Op.infer_dims]; is
     there a way to reduce the duplication here...? *)
  let reshape t ~dims =
    let dims = Iarray.to_array dims in
    match Array.count dims ~f:(fun dim -> dim = -1) with
    | 0 -> reshape' t ~dims
    | 1 ->
      let length_without_unknown_dim =
        Array.filter dims ~f:(fun dim -> dim <> -1) |> Array.fold ~init:1 ~f:( * )
      in
      let length = length t in
      (match length % length_without_unknown_dim with
       | 0 ->
         let dims =
           Array.map dims ~f:(fun dim ->
             if dim = -1 then length / length_without_unknown_dim else dim)
         in
         reshape' t ~dims
       | _ ->
         raise_s
           [%message
             "reshape: no valid implicit dimension" (length : int) (dims : int array)])
    | _ -> raise_s [%message "reshape: more than one -1 in dims" (dims : int array)]
  ;;

  let sub_left (type a) (T { bigarray; mapping } : a t) ~pos ~len : a t =
    T { bigarray = Bigarray.Genarray.sub_left bigarray pos len; mapping }
  ;;

  (* TODO: write a ppx that allows writing [5t] or [5.5t] which expands to
     [Tensor.of_float (Int.to_float 5)] and [Tensor.of_float 5.5]. See
     janestreet/ppx_fixed_literal for prior art. *)
  let of_lit (type a) (type_ : a Type.t) f =
    let t = create_uninitialized type_ [||] in
    set t [::] f;
    t
  ;;

  let%expect_test "of_float" =
    let t = of_lit Float 5. in
    [%sexp_of: float t] t |> print_s;
    [%expect {| 5 |}]
  ;;

  let of_list (type a) (type_ : a Type.t) (l : a list) : a t =
    let t = create_uninitialized type_ [| List.length l |] in
    List.iteri l ~f:(fun i x -> set t [: i :] x);
    t
  ;;

  let%expect_test "of_list" =
    let t = of_list Float [ 1.; 2.; 3. ] in
    [%sexp_of: float t] t |> print_s;
    [%expect {| (1 2 3) |}]
  ;;

  let of_list2_exn (type a) (type_ : a Type.t) l : a t =
    match List.map ~f:List.length l |> List.dedup_and_sort ~compare:Int.compare with
    | [ row_length ] ->
      let t = create_uninitialized type_ [| List.length l; row_length |] in
      List.iteri l ~f:(fun i row -> List.iteri row ~f:(fun j x -> set t [: i; j :] x));
      t
    | row_lengths ->
      raise_s [%message "of_list2_exn: non-rectangular list" (row_lengths : int list)]
  ;;

  let%expect_test "of_list2_exn" =
    let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
    [%sexp_of: float t] t |> print_s;
    [%expect {| ((1 2) (3 4)) |}]
  ;;

  let create (type a) (type_ : a Type.t) ~dims (value : a) : a t =
    let t = create_uninitialized type_ (Iarray.to_array dims) in
    fill t value;
    t
  ;;

  let zeros ~dims = create Float ~dims 0.
  let ones ~dims = create Float ~dims 1.

  let arange n =
    let t = create_uninitialized Float [| n |] in
    for i = 0 to n - 1 do
      set t [: i :] (Int.to_float i)
    done;
    t
  ;;

  let%expect_test "arange" =
    arange 12 |> [%sexp_of: float t] |> print_s;
    [%expect {| (0 1 2 3 4 5 6 7 8 9 10 11) |}];
    arange 12 |> reshape ~dims:[: 6; 2 :] |> [%sexp_of: float t] |> print_s;
    [%expect {| ((0 1) (2 3) (4 5) (6 7) (8 9) (10 11)) |}];
    arange 12 |> reshape ~dims:[: 3; 4 :] |> [%sexp_of: float t] |> print_s;
    [%expect {| ((0 1 2 3) (4 5 6 7) (8 9 10 11)) |}]
  ;;

  let mapi type_ t ~f = init type_ ~dims:(dims t) ~f:(fun index -> f index (get t index))
  let map type_ t ~f = mapi type_ t ~f:(fun _index value -> f value)

  let map2 (type a) (type_ : a Type.t) t1 t2 ~f =
    let dims1 = dims t1 in
    let dims2 = dims t2 in
    if not ([%compare.equal: int iarray] dims1 dims2)
    then
      raise_s
        [%message "Tensor.map2: dims mismatch" (dims1 : int iarray) (dims2 : int iarray)];
    init type_ ~dims:dims1 ~f:(fun index -> f (get t1 index) (get t2 index))
  ;;

  let iteri t ~f =
    (* TODO: figure out a way to iterate over indices and get rid of this hack. *)
    let (_ : _ t) =
      mapi Bool t ~f:(fun index value ->
        f index value;
        false)
    in
    ()
  ;;

  let iter t ~f = iteri t ~f:(fun _index value -> f value)

  let allclose (type a) ?(equal_nan = false) (t1 : a t) (t2 : a t) =
    [%equal: int iarray] (dims t1) (dims t2)
    &&
    let is_equal = ref true in
    iteri t1 ~f:(fun index value1 ->
      let value2 = get t2 index in
      is_equal
      := !is_equal
         &&
         match type_ t1 with
         | Float ->
           (match Float.is_nan value1, Float.is_nan value2 with
            | true, true -> equal_nan
            | true, false | false, true -> false
            | false, false -> Float.robustly_compare value1 value2 = 0)
         | Bool -> Bool.equal value1 value2
         | Int64 -> Int64.equal value1 value2);
    !is_equal
  ;;

  let matmul
    (T { bigarray = a; mapping = Float } as lhs : float t)
    (T { bigarray = b; mapping = Float } as rhs : float t)
    =
    let%tydi { lhs; rhs; matrix_output; output } =
      Matmul_shape.create_exn ~lhs:(dims lhs) ~rhs:(dims rhs)
    in
    let batch_rank = Iarray.length matrix_output - 2 in
    (* Flatten the batch axes into a view, projecting each output index back onto each
       input's non-singleton axes without copying broadcast matrices. *)
    let view data dims =
      let rank = Iarray.length dims in
      let batch = Iarray.subo dims ~len:(rank - 2) in
      let count = Iarray.fold batch ~init:1 ~f:( * ) in
      let padding = batch_rank - Iarray.length batch in
      let batch_index index =
        Iarray.foldi batch ~init:0 ~f:(fun i acc dim ->
          if dim = 1 then acc else (acc * dim) + index.:(padding + i))
      in
      Bigarray.reshape_3 data count dims.:(rank - 2) dims.:(rank - 1), batch_index
    in
    let a, left_index = view a lhs
    and b, right_index = view b rhs in
    let k = Iarray.last_exn lhs in
    init Float ~dims:matrix_output ~f:(fun index ->
      let ai = left_index index
      and bi = right_index index in
      let i = index.:(batch_rank)
      and j = index.:(batch_rank + 1) in
      let acc = ref 0. in
      for l = 0 to k - 1 do
        acc := !acc +. (a.{ai, i, l} *. b.{bi, l, j})
      done;
      !acc)
    |> reshape ~dims:output
  ;;

  let permute t ~axes =
    let out_dims = Iarray.map axes ~f:(Iarray.get (dims t)) in
    let inverse = Op.inverse_permutation_exn axes in
    init (type_ t) ~dims:out_dims ~f:(fun index ->
      get t (Iarray.map inverse ~f:(Iarray.get index)))
  ;;

  let reduce_single_axis t ~axis ~keep_dim ~kind =
    let identity, combine =
      match kind with
      | `Sum -> 0., ( +. )
      | `Max -> Float.neg_infinity, Float.max
      | `Min -> Float.infinity, Float.min
    in
    let dims = Iarray.to_array (dims t) in
    let dims_length = Array.length dims in
    if axis < 0 || axis >= dims_length
    then raise_s [%message "reduce_single_axis: axis out of bounds" (axis : int)];
    let dims_left = Array.subo dims ~len:axis in
    let dims_right = Array.subo dims ~pos:(axis + 1) ~len:(dims_length - axis - 1) in
    let result_dims =
      Array.concat [ dims_left; (if keep_dim then [| 1 |] else [||]); dims_right ]
    in
    init Float ~dims:(Iarray.of_array result_dims) ~f:(fun index ->
      (* [Iarray.to_array] returns a fresh array we can mutate as scratch for [get]. *)
      let index = Iarray.to_array index in
      let index =
        if keep_dim
        then index
        else
          Array.init dims_length ~f:(fun i ->
            match Ordering.of_int (Int.compare i axis) with
            | Less -> index.(i)
            | Equal -> 0
            | Greater -> index.(i - 1))
      in
      let acc = ref identity in
      for i = 0 to dims.(axis) - 1 do
        index.(axis) <- i;
        acc := combine !acc (get t (Iarray.of_array index))
      done;
      !acc)
  ;;

  let%expect_test "reduce_single_axis" =
    let sum_single_axis = reduce_single_axis ~kind:`Sum in
    let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
    sum_single_axis t ~axis:0 ~keep_dim:false |> [%sexp_of: float t] |> print_s;
    [%expect {| (4 6) |}];
    sum_single_axis t ~axis:0 ~keep_dim:true |> [%sexp_of: float t] |> print_s;
    [%expect {| ((4 6)) |}];
    sum_single_axis t ~axis:1 ~keep_dim:false |> [%sexp_of: float t] |> print_s;
    [%expect {| (3 7) |}];
    sum_single_axis t ~axis:1 ~keep_dim:true |> [%sexp_of: float t] |> print_s;
    [%expect {| ((3) (7)) |}]
  ;;
end

type t = T : 'a Typed.t -> t

let sexp_of_t (T t) =
  let sexp_of_a = Typed.sexp_of_a t in
  [%sexp_of: a Typed.t] t
;;

let of_typed (type a) (t : a Typed.t) = T t

let to_typed_exn (type a) (type_ : a Type.t) (T t) : a Typed.t =
  match type_, Typed.type_ t with
  | Bool, Bool -> t
  | Float, Float -> t
  | Int64, Int64 -> t
  | _, _ ->
    raise_s [%message "to_typed: type mismatch" (type_ : _ Type.t) (t : _ Typed.t)]
;;

let dims (T t) = Typed.dims t
let type_ (T t) : Type.Packed.t = T (Typed.type_ t)
let shape (T t) = Typed.shape t
let num_dims (T t) = Typed.num_dims t
let length (T t) = Typed.length t

let item_exn (type a) (type_ : a Type.t) (T t) : a =
  match type_, Typed.type_ t with
  | Bool, Bool -> Typed.item t
  | Float, Float -> Typed.item t
  | Int64, Int64 -> Typed.item t
  | _, _ ->
    raise_s [%message "item_exn: type mismatch" (type_ : _ Type.t) (t : _ Typed.t)]
;;

let get_exn (type a) (type_ : a Type.t) (T t) index : a =
  match type_, Typed.type_ t with
  | Bool, Bool -> Typed.get t index
  | Float, Float -> Typed.get t index
  | Int64, Int64 -> Typed.get t index
  | _, _ -> raise_s [%message "get_exn: type mismatch" (type_ : _ Type.t) (t : _ Typed.t)]
;;

let left_slice (T t) ~indices = T (Typed.left_slice t ~indices)
let sub_left (T t) ~pos ~len = T (Typed.sub_left t ~pos ~len)
let init (type a) (type_ : a Type.t) ~dims ~f = T (Typed.init type_ ~dims ~f)
let of_list (type a) (type_ : a Type.t) (l : a list) = T (Typed.of_list type_ l)

let of_list2_exn (type a) (type_ : a Type.t) (l : a list list) =
  T (Typed.of_list2_exn type_ l)
;;

let of_lit type_ lit = T (Typed.of_lit type_ lit)
let zeros ~dims = T (Typed.zeros ~dims)

let allclose ?equal_nan (T t1) (T t2) =
  match Typed.type_ t1, Typed.type_ t2 with
  | Bool, Bool -> Typed.allclose ?equal_nan t1 t2
  | Float, Float -> Typed.allclose ?equal_nan t1 t2
  | Int64, Int64 -> Typed.allclose ?equal_nan t1 t2
  | _, _ -> false
;;

let indices values =
  init Int64 ~dims:[: Iarray.length values :] ~f:(fun i -> Int64.of_int values.:(i.:(0)))
;;

let flat_indices indices =
  let bigarray = to_typed_exn Int64 indices |> Typed.to_int64_bigarray in
  Bigarray.reshape_1 bigarray (length indices)
;;

let check_indices_exn indices ~size =
  (* Even an empty result can have out-of-bounds indices when a different axis has length
     zero. Check the entire index tensor independently of the result. *)
  let flat = flat_indices indices in
  let limit = Int64.of_int size in
  for i = 0 to Bigarray.Array1.dim flat - 1 do
    let index = flat.{i} in
    if Int64.(index < 0L || index >= limit)
    then invalid_arg [%string "index %{index#Int64} out of bounds for size %{size#Int}"]
  done
;;

let clamped_indices indices ~size =
  let flat = flat_indices indices in
  let last = Int64.of_int (size - 1) in
  Iarray.init (Bigarray.Array1.dim flat) ~f:(fun i ->
    Int64.clamp_exn flat.{i} ~min:0L ~max:last |> Int64.to_int_exn)
;;

let select_slices t ~dim ~size ~index =
  let dims = Iarray.set (Typed.dims t) dim size in
  Typed.init (Typed.type_ t) ~dims ~f:(fun position ->
    Typed.get t (Iarray.update position dim ~f:index))
;;

let eval_unchecked (op : t Op.t) =
  let reduce value ~kind ~dims ~keep_dims =
    let t = to_typed_exn Float value in
    let rank = Typed.num_dims t in
    (* Reducing in descending order preserves the remaining axis indices. *)
    let axes =
      match dims with
      | `Just dims ->
        Nonempty_list.to_list dims
        |> List.map ~f:(fun dim -> if dim < 0 then rank + dim else dim)
        |> List.sort ~compare:(Comparable.reverse Int.compare)
      | `All -> List.init rank ~f:(fun i -> rank - 1 - i)
    in
    T
      (List.fold axes ~init:t ~f:(fun t axis ->
         Typed.reduce_single_axis t ~axis ~keep_dim:keep_dims ~kind))
  in
  match op with
  | Unary (kind, T t) ->
    (match Typed.type_ t with
     | Bool | Int64 -> raise_s [%message "eval_op: expected float tensor" (op : t Op.t)]
     | Float ->
       let f =
         match kind with
         | Neg -> Float.neg
         | Sin -> Float.sin
         | Cos -> Float.cos
         | Sqrt -> Float.sqrt
         | Exp -> Float.exp
         | Log -> Float.log
         | Sigmoid ->
           fun x ->
             if Float.is_non_negative x
             then 1. /. (1. +. Float.exp (-.x))
             else Float.exp x /. (1. +. Float.exp x)
       in
       T (Typed.map Float t ~f))
  | Binary (kind, T t1, T t2) ->
    (match Typed.type_ t1, Typed.type_ t2 with
     | Bool, Bool ->
       (match kind with
        | Add | Sub | Mul | Div | Maximum | Minimum | Gt | Lt ->
          raise_s [%message "eval_op: bool tensors not supported" (op : t Op.t)]
        | Eq -> T (Typed.map2 Bool t1 t2 ~f:Bool.equal))
     | Float, Float ->
       (match kind with
        | Add -> T (Typed.map2 Float t1 t2 ~f:( +. ))
        | Sub -> T (Typed.map2 Float t1 t2 ~f:( -. ))
        | Mul -> T (Typed.map2 Float t1 t2 ~f:( *. ))
        | Div -> T (Typed.map2 Float t1 t2 ~f:( /. ))
        | Maximum -> T (Typed.map2 Float t1 t2 ~f:Float.max)
        | Minimum -> T (Typed.map2 Float t1 t2 ~f:Float.min)
        | Eq -> T (Typed.map2 Bool t1 t2 ~f:Float.O.( = ))
        | Gt -> T (Typed.map2 Bool t1 t2 ~f:Float.O.( > ))
        | Lt -> T (Typed.map2 Bool t1 t2 ~f:Float.O.( < )))
     | Int64, _ | _, Int64 ->
       raise_s [%message "eval_op: integer arithmetic not supported" (op : t Op.t)]
     | Bool, Float | Float, Bool ->
       raise_s [%message "eval_op: mixed types not supported" (op : t Op.t)])
  | Select { mask; on_true = T on_true; on_false } ->
    let mask = to_typed_exn Bool mask in
    let type_ = Typed.type_ on_true in
    let on_false = to_typed_exn type_ on_false in
    (match Typed.num_dims mask with
     | 0 -> if Typed.item mask then T on_true else T on_false
     | _ ->
       init type_ ~dims:(Typed.dims on_true) ~f:(fun index ->
         Typed.get (if Typed.get mask index then on_true else on_false) index))
  | Matmul (a, b) -> T (Typed.matmul (to_typed_exn Float a) (to_typed_exn Float b))
  | Transpose (T t) ->
    T (Typed.permute t ~axes:(Op.transpose_axes ~rank:(Typed.num_dims t)))
  | Permute { value = T t; axes } -> T (Typed.permute t ~axes)
  | Sum { value; dims; keep_dims } -> reduce value ~kind:`Sum ~dims ~keep_dims
  | Max { value; dims; keep_dims } -> reduce value ~kind:`Max ~dims ~keep_dims
  | Min { value; dims; keep_dims } -> reduce value ~kind:`Min ~dims ~keep_dims
  | Broadcast { value = T t; dims = to_dims } ->
    let from_dims = Iarray.to_array (Typed.dims t) in
    let dims_padding_length = Iarray.length to_dims - Array.length from_dims in
    T
      (Typed.init (Typed.type_ t) ~dims:to_dims ~f:(fun index ->
         let index = Iarray.to_array index in
         let from_index =
           Array.subo index ~pos:dims_padding_length ~len:(Array.length from_dims)
           |> Array.map2_exn from_dims ~f:(fun from_dim index_dim ->
             if from_dim = 1 then 0 else index_dim)
         in
         Typed.get t (Iarray.of_array from_index)))
  | Reshape { value = T t; dims = to_dims } -> T (Typed.reshape t ~dims:to_dims)
  | Slice { value = T t; dim; start; stop } ->
    T (select_slices t ~dim ~size:(stop - start) ~index:(( + ) start))
  | Concat { values; dim } ->
    let (T first) = Nonempty_list.hd values in
    let type_ = Typed.type_ first in
    let size = Nonempty_list.sum (module Int) values ~f:(fun t -> (dims t).:(dim)) in
    let dims = Iarray.set (Typed.dims first) dim size in
    let result = Typed.create_uninitialized type_ (Iarray.to_array dims) in
    let (_ : int) =
      Nonempty_list.fold values ~init:0 ~f:(fun offset value ->
        let t = to_typed_exn type_ value in
        Typed.iteri t ~f:(fun index x ->
          Typed.set result (Iarray.update index dim ~f:(( + ) offset)) x);
        offset + (Typed.dims t).:(dim))
    in
    T result
  | Gather { value = T t; dim; indices } ->
    let out = Op.map op ~f:shape |> Op.infer_shape_exn in
    let index = clamped_indices indices ~size:(Typed.dims t).:(dim) in
    let flat =
      select_slices t ~dim ~size:(Iarray.length index) ~index:(Iarray.get index)
    in
    T (Typed.reshape flat ~dims:out.dims)
  | Scatter_add { value; dim; indices; size } ->
    let out = Op.map op ~f:shape |> Op.infer_shape_exn in
    let index = clamped_indices indices ~size in
    let result = Typed.zeros ~dims:out.dims in
    let updates =
      Typed.reshape
        (to_typed_exn Float value)
        ~dims:(Iarray.set out.dims dim (Iarray.length index))
    in
    Typed.iteri updates ~f:(fun position x ->
      let dest = Iarray.update position dim ~f:(Iarray.get index) in
      Typed.set result dest (Typed.get result dest +. x));
    T result
;;

include Op.Make_operators (struct
    type nonrec t = t [@@deriving sexp_of]

    let eval op =
      Option.iter (Op.index_bound op ~dims) ~f:(fun (indices, size) ->
        check_indices_exn indices ~size);
      eval_unchecked op
    ;;

    let of_float float = T (Typed.of_lit Float float)
    let shape t : Shape.t = { dims = dims t; type_ = type_ t }
  end)

let%expect_test "matmul" =
  let t1 = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  let t2 = of_list2_exn Float [ [ 5.; 6. ]; [ 7.; 8. ] ] in
  matmul t1 t2 |> [%sexp_of: t] |> print_s;
  [%expect {| ((19 22) (43 50)) |}];
  let t2 = of_list Float [ 5.; 6. ] in
  matmul t1 t2 |> [%sexp_of: t] |> print_s;
  [%expect {| (17 39) |}]
;;

let%expect_test "transpose" =
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  transpose t |> [%sexp_of: t] |> print_s;
  [%expect {| ((1 3) (2 4)) |}]
;;

let%expect_test "sum" =
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  sum t ~keep_dims:false |> [%sexp_of: t] |> print_s;
  [%expect {| 10 |}];
  sum t ~keep_dims:true |> [%sexp_of: t] |> print_s;
  [%expect {| ((10)) |}]
;;

let%expect_test "mean" =
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  mean t ~keep_dims:false |> [%sexp_of: t] |> print_s;
  [%expect {| 2.5 |}];
  mean t ~keep_dims:true |> [%sexp_of: t] |> print_s;
  [%expect {| ((2.5)) |}]
;;

let%expect_test "var" =
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  var t ~keep_dims:false |> [%sexp_of: t] |> print_s;
  [%expect {| 1.6666666666666667 |}];
  var t ~keep_dims:true |> [%sexp_of: t] |> print_s;
  [%expect {| ((1.6666666666666667)) |}]
;;

let%expect_test "std" =
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  std t ~keep_dims:false |> [%sexp_of: t] |> print_s;
  [%expect {| 1.2909944487358056 |}];
  std t ~keep_dims:true |> [%sexp_of: t] |> print_s;
  [%expect {| ((1.2909944487358056)) |}]
;;

let%expect_test "broadcast" =
  let broadcast_and_print t ~dims:dims' =
    let t = broadcast t ~dims:dims' in
    print_s [%message "" (t : t) ~dims:(dims t : int iarray)]
  in
  let t = of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  broadcast_and_print t ~dims:[: 1; 2; 2 :];
  [%expect {| ((t (((1 2) (3 4)))) (dims (1 2 2))) |}];
  broadcast_and_print t ~dims:[: 2; 2; 2 :];
  [%expect {| ((t (((1 2) (3 4)) ((1 2) (3 4)))) (dims (2 2 2))) |}]
;;

(* Box-Muller transform *)
let normal ?(mean = 0.) ?(std = 1.) ~dims ~rng () =
  let rec rejection_sample_unit_normal rng =
    let x1 = Splittable_random.float rng ~lo:(-1.) ~hi:1. in
    let x2 = Splittable_random.float rng ~lo:(-1.) ~hi:1. in
    let r2 = (x1 *. x1) +. (x2 *. x2) in
    match Float.O.(r2 >= 1. || r2 = 0.) with
    | true -> rejection_sample_unit_normal rng
    | false ->
      let f = Float.sqrt (-2. *. Float.log r2 /. r2) *. std in
      (f *. x1) +. mean, (f *. x2) +. mean
  in
  let next = ref None in
  init Float ~dims ~f:(fun _index ->
    match !next with
    | Some value ->
      next := None;
      value
    | None ->
      let value1, value2 = rejection_sample_unit_normal rng in
      next := Some value2;
      value1)
;;

let%expect_test "normal" =
  let rng = Splittable_random.of_int 0 in
  normal ~dims:[: 2; 2 :] ~rng () |> [%sexp_of: t] |> print_s;
  [%expect
    {|
    ((0.39995642633665462 1.1602368073797789)
     (1.1461698444484156 -0.27508260258159217))
    |}];
  let t = normal ~dims:[: 10000 :] ~rng () in
  let mean = mean t |> item_exn Float in
  let std = std t |> item_exn Float in
  print_s [%message "" (mean : float) (std : float)];
  [%expect {| ((mean 0.0026463860836857694) (std 0.98795664491502377)) |}]
;;

module With_shape = struct
  type nonrec t = t

  let sexp_of_t t = [%sexp { dims : int iarray = dims t; tensor : t = t }]
end

module Just_shape = struct
  type nonrec t = t

  let sexp_of_t t = [%sexp_of: int iarray] (dims t)
end

module For_testing = struct
  let eval_unchecked = eval_unchecked
end

module Private = struct
  let to_bigarray (T { bigarray; mapping = Float } : float Typed.t)
    : (float, Bigarray.float64_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let to_char_bigarray (T { bigarray; mapping = Bool } : bool Typed.t)
    : (char, Bigarray.int8_unsigned_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let to_int64_bigarray = Typed.to_int64_bigarray
  let of_int64_bigarray bigarray = Typed.T { bigarray; mapping = Int64 }
  let of_float_bigarray bigarray = Typed.T { bigarray; mapping = Float }
  let of_char_bigarray bigarray = Typed.T { bigarray; mapping = Bool }
end
