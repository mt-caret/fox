open! Core
open! Ox_kernel

module Typed = struct
  type ('physical_type, 'physical_layout, 'logical_type) mapping =
    | Float : (float, Bigarray.float64_elt, float) mapping
    | Float32 : (float, Bigarray.float32_elt, float32) mapping
    | Bfloat16 : (int, Bigarray.int16_unsigned_elt, Bfloat16.t) mapping
    | Bool : (char, Bigarray.int8_unsigned_elt, bool) mapping
    | Int64 : (int64, Bigarray.int64_elt, int64) mapping

  type _ t =
    | T :
        { bigarray :
            ('physical_type, 'physical_layout, Bigarray.c_layout) Bigarray.Genarray.t
        ; dims : int iarray
        ; flat : ('physical_type, 'physical_layout, Bigarray.c_layout) Bigarray.Array1.t
        ; mapping : ('physical_type, 'physical_layout, 'logical_type) mapping
        }
        -> 'logical_type t

  let dims (T { dims; bigarray = _; flat = _; mapping = _ }) = dims

  let type_ (type a) (T { dims = _; bigarray = _; flat = _; mapping } : a t) : a Type.t =
    match mapping with
    | Float -> Float
    | Float32 -> Float32
    | Bfloat16 -> Bfloat16
    | Bool -> Bool
    | Int64 -> Int64
  ;;

  let to_int64_bigarray (T { dims = _; bigarray; flat = _; mapping = Int64 } : int64 t)
    : (int64, Bigarray.int64_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let shape t : Shape.t = { dims = dims t; type_ = T (type_ t) }
  let num_dims t = Iarray.length (dims t)
  let length (T { dims = _; bigarray = _; flat; mapping = _ }) = Bigarray.Array1.dim flat

  let char_to_bool = function
    | '\000' -> false
    | '\001' -> true
    | value -> raise_s [%message "Tensor.char_to_bool: bool out of range" (value : char)]
  ;;

  let char_of_bool = function
    | false -> '\000'
    | true -> '\001'
  ;;

  (* Keep a one-dimensional view for native scalar access at every rank, including rank
     zero. Generic Bigarray.get returns a boxed float even for float32 storage. The view
     shares the underlying memory, including for slices. *)
  let of_bigarray mapping bigarray =
    let dims = Bigarray.Genarray.dims bigarray |> Iarray.of_array in
    let flat =
      match dims with
      | [: _ :] -> Bigarray.array1_of_genarray bigarray
      | _ -> Bigarray.reshape_1 bigarray (Iarray.fold dims ~init:1 ~f:( * ))
    in
    T { dims; bigarray; flat; mapping }
  ;;

  let create_uninitialized (type a) (type_ : a Type.t) dims : a t =
    let create kind = Bigarray.Genarray.create kind Bigarray.c_layout dims in
    match type_ with
    | Float -> of_bigarray Float (create Bigarray.float64)
    | Float32 -> of_bigarray Float32 (create Bigarray.float32)
    | Bfloat16 -> of_bigarray Bfloat16 (create Bigarray.int16_unsigned)
    | Int64 -> of_bigarray Int64 (create Bigarray.int64)
    | Bool -> of_bigarray Bool (create Bigarray.char)
  ;;

  let[@zero_alloc] offset t (index @ local) =
    let dims = dims t in
    let rank = Iarray.length dims in
    if Iarray.length index <> rank then invalid_arg "Tensor: wrong number of indices";
    let mutable offset = 0 in
    for axis = 0 to rank - 1 do
      let i = index.:(axis) in
      let size = dims.:(axis) in
      if i < 0 || i >= size then invalid_arg "Tensor: index out of bounds";
      offset <- (offset * size) + i
    done;
    offset
  ;;

  let[@zero_alloc] check_scalar t =
    if num_dims t <> 0
    then raise_s [%message "Tensor.item: dims > 0" ~dims:(dims t : int iarray)]
  ;;

  let check_same_dims t1 t2 =
    let dims1 = dims t1 in
    let dims2 = dims t2 in
    if not ([%compare.equal: int iarray] dims1 dims2)
    then
      raise_s
        [%message "Tensor.map2: dims mismatch" (dims1 : int iarray) (dims2 : int iarray)]
  ;;

  let iter_indices dims ~f =
    let rank = Iarray.length dims in
    let index = Array.create ~len:rank 0 in
    let rec loop axis offset =
      if axis = rank
      then f offset (Iarray.of_array index)
      else (
        let size = dims.:(axis) in
        for i = 0 to size - 1 do
          index.(axis) <- i;
          loop (axis + 1) ((offset * size) + i)
        done)
    in
    if not (Iarray.exists dims ~f:(( = ) 0)) then loop 0 0
  ;;

  [%%template
  module [@kind float32] Scalar = struct
    type elt = f32
    type boxed = float32

    let type_ = Type.Float32

    let flat (T { dims = _; bigarray = _; flat; mapping = Float32 } : boxed t)
      : (float, Bigarray.float32_elt, _) Bigarray.Array1.t
      =
      flat
    ;;

    let get = Unboxed_indexing.Bigarray.Array1.get_float32
    let set = Unboxed_indexing.Bigarray.Array1.set_float32
    let get3 = Unboxed_indexing.Bigarray.Array3.get_float32
    let add = F32.add
    let mul = F32.mul
    let zero = F32.zero
  end

  module [@kind float64] Scalar = struct
    type elt = f64
    type boxed = float

    let type_ = Type.Float

    let flat (T { dims = _; bigarray = _; flat; mapping = Float } : boxed t)
      : (float, Bigarray.float64_elt, _) Bigarray.Array1.t
      =
      flat
    ;;

    let get = Unboxed_indexing.Bigarray.Array1.get_float64
    let set = Unboxed_indexing.Bigarray.Array1.set_float64
    let get3 = Unboxed_indexing.Bigarray.Array3.get_float64
    let add = F64.add
    let mul = F64.O.( * )
    let zero = F64.zero
  end

  module [@kind bits64] Scalar = struct
    type elt = i64
    type boxed = int64

    let type_ = Type.Int64

    let flat (T { dims = _; bigarray = _; flat; mapping = Int64 } : boxed t)
      : (int64, Bigarray.int64_elt, _) Bigarray.Array1.t
      =
      flat
    ;;

    let get = Unboxed_indexing.Bigarray.Array1.get_int64
    let set = Unboxed_indexing.Bigarray.Array1.set_int64
  end

  module [@kind k = (float32, float64, bits64)] Unboxed = struct
    module S = Scalar [@kind k]

    type nonrec t = S.boxed t
    type elt = S.elt

    let get t (index @ local) = S.get (S.flat t) (offset t index)
    let set t (index @ local) x = S.set (S.flat t) (offset t index) x

    let item t =
      check_scalar t;
      S.get (S.flat t) 0
    ;;

    let fill t x =
      let flat = S.flat t in
      for i = 0 to Bigarray.Array1.dim flat - 1 do
        S.set flat i x
      done
    ;;

    let create ~dims x =
      let t = create_uninitialized S.type_ (Iarray.to_array dims) in
      fill t x;
      t
    ;;

    let of_lit x = create ~dims:[::] x

    let init_flat ~dims ~(f @ local) =
      let t = create_uninitialized S.type_ (Iarray.to_array dims) in
      let flat = S.flat t in
      for i = 0 to Bigarray.Array1.dim flat - 1 do
        S.set flat i (f i)
      done;
      t
    ;;

    let[@inline always] init_rows
      ~rows
      ~columns
      ~(f : (row:int -> (column:int -> elt) @ local) @ local)
      =
      let t = create_uninitialized S.type_ [| rows; columns |] in
      let flat = S.flat t in
      for row = 0 to rows - 1 do
        let at = f ~row in
        for column = 0 to columns - 1 do
          S.set flat ((row * columns) + column) (at ~column)
        done
      done;
      t
    ;;

    let of_iarray (a : elt iarray) =
      init_flat ~dims:[: Iarray.length a :] ~f:(fun i -> a.:(i))
    ;;

    let to_iarray t = (Iarray.init [@kind k]) (length t) ~f:(S.get (S.flat t))

    let init_indexed ~dims ~f =
      let t = create_uninitialized S.type_ (Iarray.to_array dims) in
      let flat = S.flat t in
      iter_indices dims ~f:(fun i index -> S.set flat i (f i index));
      t
    ;;

    let init ~dims ~f = init_indexed ~dims ~f:(fun _ index -> f index)

    let map t ~f =
      let flat = S.flat t in
      init_flat ~dims:(dims t) ~f:(fun i -> f (S.get flat i))
    ;;

    let map2 t1 t2 ~f =
      check_same_dims t1 t2;
      let a = S.flat t1 in
      let b = S.flat t2 in
      init_flat ~dims:(dims t1) ~f:(fun i -> f (S.get a i) (S.get b i))
    ;;

    let mapi t ~f =
      let flat = S.flat t in
      init_indexed ~dims:(dims t) ~f:(fun i index -> f index (S.get flat i))
    ;;

    let iter t ~f =
      let flat = S.flat t in
      for i = 0 to Bigarray.Array1.dim flat - 1 do
        f (S.get flat i)
      done
    ;;

    let iteri t ~f =
      let flat = S.flat t in
      iter_indices (dims t) ~f:(fun i index -> f index (S.get flat i))
    ;;
  end

  module F32_tensor = Unboxed [@kind float32]
  module F64_tensor = Unboxed [@kind float64]
  module I64_tensor = Unboxed [@kind bits64]]

  let to_int64_flat = I64_tensor.S.flat

  let get (type a) (T { dims = _; bigarray = _; mapping; flat } as t : a t) index : a =
    match mapping with
    | Float -> F64_tensor.get t index |> F64.box
    | Float32 -> F32_tensor.get t index |> F32.box
    | Int64 -> I64_tensor.get t index |> I64.box
    | Bfloat16 -> Bfloat16.of_bits_exn flat.{offset t index}
    | Bool -> char_to_bool flat.{offset t index}
  ;;

  let item t =
    check_scalar t;
    get t [::]
  ;;

  let set
    (type a)
    (T { dims = _; bigarray = _; mapping; flat } as t : a t)
    index
    (value : a)
    =
    match mapping with
    | Float -> F64_tensor.set t index (F64.unbox value)
    | Float32 -> F32_tensor.set t index (F32.unbox value)
    | Int64 -> I64_tensor.set t index (I64.unbox value)
    | Bfloat16 -> flat.{offset t index} <- Bfloat16.to_bits value
    | Bool -> flat.{offset t index} <- char_of_bool value
  ;;

  let init (type a) (type_ : a Type.t) ~dims ~(f : int iarray -> a) : a t =
    match type_ with
    | Float -> F64_tensor.init ~dims ~f:(fun index -> F64.unbox (f index))
    | Float32 -> F32_tensor.init ~dims ~f:(fun index -> F32.unbox (f index))
    | Int64 -> I64_tensor.init ~dims ~f:(fun index -> I64.unbox (f index))
    | Bfloat16 ->
      let t = create_uninitialized Bfloat16 (Iarray.to_array dims) in
      let (T { dims = _; bigarray = _; mapping = Bfloat16; flat }) = t in
      iter_indices dims ~f:(fun i index -> flat.{i} <- Bfloat16.to_bits (f index));
      t
    | Bool ->
      let t = create_uninitialized Bool (Iarray.to_array dims) in
      let (T { dims = _; bigarray = _; mapping = Bool; flat }) = t in
      iter_indices dims ~f:(fun i index -> flat.{i} <- char_of_bool (f index));
      t
  ;;

  let fill (type a) (T { dims = _; bigarray; flat = _; mapping } : a t) (value : a) =
    match mapping with
    | Float -> Bigarray.Genarray.fill bigarray value
    | Float32 -> Bigarray.Genarray.fill bigarray (Float32.to_float value)
    | Int64 -> Bigarray.Genarray.fill bigarray value
    | Bfloat16 -> Bigarray.Genarray.fill bigarray (Bfloat16.to_bits value)
    | Bool -> Bigarray.Genarray.fill bigarray (char_of_bool value)
  ;;

  let left_slice (type a) (T { dims = _; bigarray; flat = _; mapping } : a t) ~indices
    : a t
    =
    of_bigarray mapping (Bigarray.Genarray.slice_left bigarray (Iarray.to_array indices))
  ;;

  let sexp_of_a (type a) (t : a t) : a -> Sexp.t =
    match type_ t with
    | Float -> [%sexp_of: float]
    | Float32 -> [%sexp_of: Float32.t]
    | Bfloat16 -> [%sexp_of: Bfloat16.t]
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

  let reshape' (type a) (T { dims = _; bigarray; flat = _; mapping } : a t) ~dims : a t =
    of_bigarray mapping (Bigarray.reshape bigarray dims)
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

  let sub_left (type a) (T { dims = _; bigarray; flat = _; mapping } : a t) ~pos ~len
    : a t
    =
    of_bigarray mapping (Bigarray.Genarray.sub_left bigarray pos len)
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
  let arange n = F64_tensor.init_flat ~dims:[: n :] ~f:F64.of_int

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

  let map2 out_type t1 t2 ~f =
    let lhs = Type.Packed.T (type_ t1) in
    let rhs = Type.Packed.T (type_ t2) in
    if Type.Packed.is_float lhs
       && Type.Packed.is_float rhs
       && not (Type.Packed.equal lhs rhs)
    then invalid_arg "Tensor.map2: precision mismatch";
    check_same_dims t1 t2;
    init out_type ~dims:(dims t1) ~f:(fun index -> f (get t1 index) (get t2 index))
  ;;

  let iteri t ~f = iter_indices (dims t) ~f:(fun _ index -> f index (get t index))
  let iter t ~f = iteri t ~f:(fun _index value -> f value)

  let allclose (type a) ?(equal_nan = false) (t1 : a t) (t2 : a t) =
    Shape.equal (shape t1) (shape t2)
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
         | Float32 ->
           Float32.(value1 = value2)
           || (equal_nan && Float32.is_nan value1 && Float32.is_nan value2)
           || (Float32.is_finite value1
               && Float32.is_finite value2
               && Float32.(
                    abs (value1 - value2)
                    <= 1e-6s + (1e-5s * max (abs value1) (abs value2))))
         | Bfloat16 ->
           let a = Bfloat16.to_float32 value1
           and b = Bfloat16.to_float32 value2 in
           Float32.(a = b || (equal_nan && is_nan a && is_nan b))
         | Bool -> Bool.equal value1 value2
         | Int64 -> Int64.equal value1 value2);
    !is_equal
  ;;

  let%template[@kind k = (float32, float64)] matmul_arrays a b =
    let module S = Scalar [@kind k] in
    let module Output = Unboxed [@kind k] in
    let dims a = Iarray.of_array (Bigarray.Genarray.dims a) in
    let%tydi { lhs; rhs; matrix_output; output } =
      Matmul_shape.create_exn ~lhs:(dims a) ~rhs:(dims b)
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
    Output.init ~dims:matrix_output ~f:(fun index ->
      let ai = left_index index
      and bi = right_index index in
      let i = index.:(batch_rank)
      and j = index.:(batch_rank + 1) in
      let mutable acc = S.zero in
      for l = 0 to k - 1 do
        let x = S.get3 a ai i l in
        let y = S.get3 b bi l j in
        acc <- S.add acc (S.mul x y)
      done;
      acc)
    |> reshape ~dims:output
  ;;

  let%template matmul
    (type elt)
    (T { dims = _; bigarray = a; flat = _; mapping = lhs } : elt t)
    (T { dims = _; bigarray = b; flat = _; mapping = rhs } : elt t)
    : elt t
    =
    match lhs, rhs with
    | Float, Float -> (matmul_arrays [@kind float64]) a b
    | Float32, Float32 -> (matmul_arrays [@kind float32]) a b
    | Bfloat16, Bfloat16 ->
      let promote data
        : (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Genarray.t
        =
        let t = of_bigarray Bfloat16 data in
        let (T { bigarray; mapping = Float32; dims = _; flat = _ }) =
          map Float32 t ~f:Bfloat16.to_float32
        in
        bigarray
      in
      (matmul_arrays [@kind float32]) (promote a) (promote b)
      |> map Bfloat16 ~f:Bfloat16.of_float32
    | Bool, Bool | Int64, Int64 ->
      invalid_arg "Tensor.matmul: expected floating-point inputs"
  ;;

  let permute t ~axes =
    let out_dims = Iarray.map axes ~f:(Iarray.get (dims t)) in
    let inverse = Op.inverse_permutation_exn axes in
    init (type_ t) ~dims:out_dims ~f:(fun index ->
      get t (Iarray.map inverse ~f:(Iarray.get index)))
  ;;

  let reduce_single_axis t ~axis ~keep_dim ~identity ~combine =
    let type_ = type_ t in
    let dims = Iarray.to_array (dims t) in
    let dims_length = Array.length dims in
    if axis < 0 || axis >= dims_length
    then raise_s [%message "reduce_single_axis: axis out of bounds" (axis : int)];
    let dims_left = Array.subo dims ~len:axis in
    let dims_right = Array.subo dims ~pos:(axis + 1) ~len:(dims_length - axis - 1) in
    let result_dims =
      Array.concat [ dims_left; (if keep_dim then [| 1 |] else [||]); dims_right ]
    in
    init type_ ~dims:(Iarray.of_array result_dims) ~f:(fun index ->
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
    let sum_single_axis = reduce_single_axis ~identity:0. ~combine:Float.add in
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

  (* Export the short names after using the scalar modules opened above. *)
  module F32 = F32_tensor
  module F64 = F64_tensor
  module I64 = I64_tensor
end

type t = T : 'a Typed.t -> t

let sexp_of_t (T t) =
  let sexp_of_a = Typed.sexp_of_a t in
  [%sexp_of: a Typed.t] t
;;

let of_typed (type a) (t : a Typed.t) = T t

let to_typed_exn (type a) (type_ : a Type.t) (T t) : a Typed.t =
  match
    Type_equal.Id.same_witness
      (Type.type_equal_id type_)
      (Type.type_equal_id (Typed.type_ t))
  with
  | Some T -> t
  | None ->
    raise_s [%message "to_typed: type mismatch" (type_ : _ Type.t) (t : _ Typed.t)]
;;

let dims (T t) = Typed.dims t
let type_ (T t) : Type.Packed.t = T (Typed.type_ t)
let shape (T t) = Typed.shape t
let num_dims (T t) = Typed.num_dims t
let length (T t) = Typed.length t

let storage
  (type a b c)
  (expected : (a, b, c) Typed.mapping)
  (T { bigarray; mapping; flat = _; dims = _ } : c Typed.t)
  : (a, b, Bigarray.c_layout) Bigarray.Genarray.t
  =
  match expected, mapping with
  | Float, Float -> bigarray
  | Float32, Float32 -> bigarray
  | Bfloat16, Bfloat16 -> bigarray
  | Bool, Bool -> bigarray
  | Int64, Int64 -> bigarray
;;

let stack xs =
  let module B = Bigarray.Genarray in
  let n = Iarray.length xs in
  if n = 0 then invalid_arg "Tensor.stack: expected at least one tensor";
  let (T (T { mapping; bigarray; flat = _; dims = inner } as first)) = xs.:(0) in
  let id = Type.type_equal_id (Typed.type_ first) in
  let sources =
    Iarray.map xs ~f:(fun (T x) ->
      if not ([%equal: int iarray] (Typed.dims x) inner)
      then invalid_arg "Tensor.stack: tensor dimensions must agree";
      match Type_equal.Id.same_witness id (Type.type_equal_id (Typed.type_ x)) with
      | Some T -> storage mapping x
      | None -> invalid_arg "Tensor.stack: tensor types must agree")
  in
  let sizes = Iarray.append [: n :] inner |> Iarray.to_array in
  let out = B.create (B.kind bigarray) Bigarray.c_layout sizes in
  (* [slice_left] requires an addressable element at each slice offset. *)
  if B.size_in_bytes bigarray > 0
  then Iarray.iteri sources ~f:(fun i x -> B.blit x (B.slice_left out [| i |]));
  T (Typed.of_bigarray mapping out)
;;

let item_exn type_ t = Typed.item (to_typed_exn type_ t)
let get_exn type_ t index = Typed.get (to_typed_exn type_ t) index
let left_slice (T t) ~indices = T (Typed.left_slice t ~indices)
let sub_left (T t) ~pos ~len = T (Typed.sub_left t ~pos ~len)
let init (type a) (type_ : a Type.t) ~dims ~f = T (Typed.init type_ ~dims ~f)
let of_list (type a) (type_ : a Type.t) (l : a list) = T (Typed.of_list type_ l)

let of_list2_exn (type a) (type_ : a Type.t) (l : a list list) =
  T (Typed.of_list2_exn type_ l)
;;

let of_lit type_ lit = T (Typed.of_lit type_ lit)

let of_float ?(type_ : Type.Precision.t = Float) x =
  match type_ with
  | Float -> of_lit Float x
  | Float32 -> of_lit Float32 (Float32.of_float x)
  | Bfloat16 -> of_lit Bfloat16 (Bfloat16.of_float x)
;;

let zeros ~dims = T (Typed.zeros ~dims)

let zeros_of_shape { Shape.dims; type_ } =
  match type_ with
  | T Float -> zeros ~dims
  | T Float32 -> T (Typed.create Float32 ~dims 0.0s)
  | T Bfloat16 -> T (Typed.create Bfloat16 ~dims (Bfloat16.of_bits_exn 0))
  | T Bool -> T (Typed.create Bool ~dims false)
  | T Int64 -> T (Typed.create Int64 ~dims 0L)
;;

let allclose ?equal_nan (T t1) (T t2) =
  match
    Type_equal.Id.same_witness
      (Type.type_equal_id (Typed.type_ t1))
      (Type.type_equal_id (Typed.type_ t2))
  with
  | Some T -> Typed.allclose ?equal_nan t1 t2
  | None -> false
;;

let indices values =
  T
    (Typed.I64.init_flat
       ~dims:[: Iarray.length values :]
       ~f:(fun i -> I64.of_int values.:(i)))
;;

let flat_indices indices = to_typed_exn Int64 indices |> Typed.to_int64_flat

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

(* Choose the scalar operations once per tensor operation. The type witness also ensures
   that binary operands and the result have the same precision. *)
module type Floating_point = sig
  type t

  val type_ : t Type.t
  val zero : t
  val one : t
  val infinity : t
  val neg_infinity : t
  val neg : t -> t
  val sin : t -> t
  val cos : t -> t
  val tanh : t -> t
  val erf : t -> t
  val sqrt : t -> t
  val exp : t -> t
  val log : t -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val max : t -> t -> t
  val min : t -> t -> t
  val ( = ) : t -> t -> bool
  val ( > ) : t -> t -> bool
  val ( < ) : t -> t -> bool
end

let floating_point t : (module Floating_point) =
  match Type.Packed.float_exn (type_ t) with
  | Float ->
    (module struct
      include Float

      let mul = ( *. )
      let div = ( /. )
      let erf x = Stdlib.Float.erf x
      let type_ = Type.Float
    end)
  | Float32 ->
    (module struct
      include Float32.O
      include Stdlib_stable.Float32

      let type_ = Type.Float32
    end)
  | Bfloat16 ->
    (module struct
      type t = Bfloat16.t

      let type_ = Type.Bfloat16
      let zero = Bfloat16.of_float32 0.s
      let one = Bfloat16.of_float32 1.s
      let infinity = Bfloat16.of_float32 Float32.infinity
      let neg_infinity = Bfloat16.of_float32 Float32.neg_infinity
      let to_f = Bfloat16.to_float32
      let unary f x = Bfloat16.of_float32 (f (to_f x))
      let binary f x y = Bfloat16.of_float32 (f (to_f x) (to_f y))

      module F = Stdlib_stable.Float32

      let neg = unary F.neg
      let sin = unary F.sin
      let cos = unary F.cos
      let tanh = unary F.tanh
      let erf = unary F.erf
      let sqrt = unary F.sqrt
      let exp = unary F.exp
      let log = unary F.log
      let add = binary F.add
      let sub = binary F.sub
      let mul = binary F.mul
      let div = binary F.div
      let min = binary F.min
      let max = binary F.max
      let ( = ) a b = Float32.(to_f a = to_f b)
      let ( > ) a b = Float32.(to_f a > to_f b)
      let ( < ) a b = Float32.(to_f a < to_f b)
    end)
;;

let cast_float_to_int64 x =
  if Float.is_nan x
  then 0L
  else if Float.(x >= 0x1p63)
  then Int64.max_value
  else if Float.(x <= -0x1p63)
  then Int64.min_value
  else Int64.of_float x
;;

let cast_scalar (type a b) (from : a Type.t) (to_ : b Type.t) : a -> b =
  match from, to_ with
  | Float, Float -> Fn.id
  | Float32, Float32 -> Fn.id
  | Bfloat16, Bfloat16 -> Fn.id
  | Bfloat16, Float -> Bfloat16.to_float
  | Bfloat16, Float32 -> Bfloat16.to_float32
  | Bfloat16, Int64 -> fun x -> cast_float_to_int64 (Bfloat16.to_float x)
  | Bfloat16, Bool -> fun x -> Float32.(Bfloat16.to_float32 x <> 0.s)
  | Float, Bfloat16 -> Bfloat16.of_float
  | Float32, Bfloat16 -> Bfloat16.of_float32
  | Int64, Bfloat16 -> fun x -> Bfloat16.of_float32 (Float32.of_int64 x)
  | Bool, Bfloat16 -> fun x -> Bfloat16.of_float32 (if x then 1.s else 0.s)
  | Int64, Int64 -> Fn.id
  | Bool, Bool -> Fn.id
  | Float, Float32 -> fun x -> Float32.of_float x
  | Float32, Float -> fun x -> Float32.to_float x
  | Int64, Float -> fun x -> Int64.to_float x
  | Int64, Float32 -> fun x -> Float32.of_int64 x
  | Float, Int64 -> cast_float_to_int64
  | Float32, Int64 -> fun x -> cast_float_to_int64 (Float32.to_float x)
  | Bool, Float -> fun x -> if x then 1. else 0.
  | Bool, Float32 -> fun x -> if x then 1.s else 0.s
  | Bool, Int64 -> fun x -> if x then 1L else 0L
  | Float, Bool -> fun x -> Float.(x <> 0.)
  | Float32, Bool -> fun x -> Float32.(x <> 0.s)
  | Int64, Bool -> fun x -> Int64.(x <> 0L)
;;

let argmax (T t) ~dim ~keep_dims =
  let argmax (type a) (t : a Typed.t) ~greater =
    let dims = Typed.dims t in
    let n = dims.:(dim) in
    let dims = Iarray.set dims dim 1 in
    let result =
      Typed.init Int64 ~dims ~f:(fun index ->
        let best = ref 0 in
        let candidate i = Typed.get t (Iarray.set index dim i) in
        for i = 1 to n - 1 do
          if greater (candidate i) (candidate !best) then best := i
        done;
        Int64.of_int !best)
    in
    if keep_dims
    then T result
    else T (Typed.reshape result ~dims:(Op.replace_dims dims ~dim ~length:1 ~with_:[::]))
  in
  match Typed.type_ t with
  | Float -> argmax t ~greater:(fun x y -> Float.(x > y || (is_nan x && not (is_nan y))))
  | Float32 ->
    argmax t ~greater:(fun x y -> Float32.(x > y || (is_nan x && not (is_nan y))))
  | Bfloat16 ->
    argmax t ~greater:(fun x y ->
      let x = Bfloat16.to_float32 x
      and y = Bfloat16.to_float32 y in
      Float32.(x > y || (is_nan x && not (is_nan y))))
  | Int64 -> argmax t ~greater:Int64.( > )
  | Bool -> invalid_arg "argmax: expected a numeric tensor"
;;

let argsort (T t) ~dim ~descending =
  let run (type a) (t : a Typed.t) ~compare =
    let dims = Typed.dims t in
    let dim = Op.normalize_dim dims dim |> ok_exn in
    let n = dims.:(dim) in
    let result = Typed.create Int64 ~dims 0L in
    if n > 0
    then
      Typed.iter_indices (Iarray.set dims dim 1) ~f:(fun _ position ->
        let index i = Iarray.set position dim i in
        let row = Array.init n ~f:(fun i -> i, Typed.get t (index i)) in
        Array.sort row ~compare:(fun (i, x) (j, y) ->
          let c = if descending then compare y x else compare x y in
          if c = 0 then Int.compare i j else c);
        Array.iteri row ~f:(fun i (j, _) -> Typed.set result (index i) (Int64.of_int j)));
    T result
  in
  let nan_last ~is_nan ~compare a b =
    match is_nan a, is_nan b with
    | true, true -> 0
    | true, false -> 1
    | false, true -> -1
    | false, false -> compare a b
  in
  match Typed.type_ t with
  | Int64 -> run t ~compare:(fun a b -> Int64.compare a b)
  | Bfloat16 ->
    let compare = nan_last ~is_nan:Float.is_nan ~compare:Float.compare in
    run t ~compare:(fun x y -> compare (Bfloat16.to_float x) (Bfloat16.to_float y))
  | Float -> run t ~compare:(nan_last ~is_nan:Float.is_nan ~compare:Float.compare)
  | Float32 ->
    run
      t
      ~compare:
        (nan_last
           ~is_nan:(fun x -> Float32.is_nan x)
           ~compare:(fun x y -> Float32.compare x y))
  | Bool -> invalid_arg "argsort: expected numeric input"
;;

let along_axis indices ~dim ~size =
  let indices = to_typed_exn Int64 indices in
  let max = Int64.of_int (size - 1) in
  fun position ->
    let i = Int64.clamp_exn (Typed.get indices position) ~min:0L ~max in
    Iarray.set position dim (Int64.to_int_exn i)
;;

let round_fp8 ~limit ~precision ~min_quantum x =
  let value = Float32.to_float x in
  if Float.is_nan value
  then x
  else (
    let value = Float.clamp_exn value ~min:(-.limit) ~max:limit in
    (* [precision] includes the leading bit. Subnormals keep the spacing of the smallest
       normal bin. Rounding directly from Float32 avoids double rounding. *)
    let _, exponent = Float.frexp value in
    let quantum = Int.max min_quantum (exponent - precision) in
    let units = Float.round_nearest_half_to_even (Float.ldexp value (-quantum)) in
    Float32.of_float (Float.ldexp units quantum))
;;

let primitive_backend : (t iarray -> t) Type_equal.Id.t =
  Type_equal.Id.create ~name:"eager" sexp_of_opaque
;;

let eval_unchecked (op : t Op.t) =
  let reduce value ~kind ~dims ~keep_dims =
    let rank = num_dims value in
    (* Reducing in descending order preserves the remaining axis indices. *)
    let axes =
      match dims with
      | `Just dims ->
        Nonempty_list.to_list dims
        |> List.map ~f:(fun dim -> if dim < 0 then rank + dim else dim)
        |> List.sort ~compare:(Comparable.reverse Int.compare)
      | `All -> List.init rank ~f:(fun i -> rank - 1 - i)
    in
    let reduce t (identity, combine) =
      T
        (List.fold axes ~init:t ~f:(fun t axis ->
           Typed.reduce_single_axis t ~axis ~keep_dim:keep_dims ~identity ~combine))
    in
    match type_ value with
    | T Int64 ->
      reduce
        (to_typed_exn Int64 value)
        (match kind with
         | `Sum -> 0L, fun x y -> Int64.(x + y)
         | `Max -> Int64.min_value, Int64.max
         | `Min -> Int64.max_value, Int64.min)
    | T Bool -> invalid_arg "Expected a floating-point tensor"
    | T (Float | Float32 | Bfloat16) ->
      let module F = (val floating_point value) in
      reduce
        (to_typed_exn F.type_ value)
        (match kind with
         | `Sum -> F.zero, F.add
         | `Max -> F.neg_infinity, F.max
         | `Min -> F.infinity, F.min)
  in
  let index_add ~base ~updates ~dim ~indices =
    let out = Op.map op ~f:shape |> Op.infer_shape_exn in
    let index = clamped_indices indices ~size:out.dims.:(dim) in
    let module F = (val floating_point updates) in
    let result =
      match base with
      | Some x -> Typed.map F.type_ (to_typed_exn F.type_ x) ~f:Fn.id
      | None -> Typed.create F.type_ ~dims:out.dims F.zero
    in
    let updates =
      Typed.reshape
        (to_typed_exn F.type_ updates)
        ~dims:(Iarray.set out.dims dim (Iarray.length index))
    in
    Typed.iteri updates ~f:(fun position x ->
      let dest = Iarray.update position dim ~f:(Iarray.get index) in
      Typed.set result dest (F.add (Typed.get result dest) x));
    T result
  in
  match op with
  | Axis_index | Group_index _ -> of_lit Int64 0L
  | Psum x | Pmean x | Grouped { operation = Sum | Mean; axis = _; value = x } -> x
  | Grouped { operation = Permute targets; axis = _; value } ->
    (match targets.:(0) with
     | None -> zeros_of_shape (shape value)
     | Some _ -> value)
  | Grouped { operation = All_gather _ | Sum_scatter | All_to_all _; axis = _; value }
  | All_gather { value; replicas = _ }
  | Psum_scatter { value; replicas = _ } ->
    let (T t) = value in
    let out = Op.map op ~f:shape |> Op.infer_shape_exn in
    T (Typed.reshape t ~dims:out.dims)
  | Fp8_pullback _ -> Operators_intf.Fp8.unsupported ()
  | Soft_cap _ -> invalid_arg "Fox.soft_cap: requires jit"
  | Online_log_softmax _ -> invalid_arg "Fox.online_log_softmax: requires a CUDA jit"
  | Fused_qkv _ -> invalid_arg "Fox.fused_qkv: requires a CUDA jit"
  | Fused_attention _ -> invalid_arg "Fox.fused_attention: requires a CUDA jit"
  | Fused_grouped_attention _ ->
    invalid_arg "Fox.fused_grouped_attention: requires a CUDA jit"
  | Ragged_dot _ -> invalid_arg "Fox.ragged_dot: requires a CUDA jit"
  | Fused_layer_norm { kind; input = _; weight = _; eps = _; pass = _ } ->
    Operators_intf.Layer_norm.requires_cuda kind
  | Custom { primitive; operands } ->
    Primitive.find_exn primitive ~backend:primitive_backend operands
  | Quartet_linear _ -> invalid_arg "Fox.quartet_linear: use jit on CPU or CUDA"
  | Random_bits { key; dims } ->
    let key = Typed.I64.item (to_typed_exn Int64 key) in
    T
      (Typed.I64.init_flat ~dims ~f:(fun i ->
         (Splitmix64.sample [@kind bits64])
           ~constant:I64.unbox
           ~add:I64.O.( + )
           ~mul:I64.O.( * )
           ~logxor:I64.O.( lxor )
           ~shift_right_logical:I64.O.( lsr )
           ~key
           ~index:(I64.of_int i)))
  | Argsort { value; dim; descending } -> argsort value ~dim ~descending
  | Cast (T t, T type_) -> T (Typed.map type_ t ~f:(cast_scalar (Typed.type_ t) type_))
  | Argmax { value; dim; keep_dims } -> argmax value ~dim ~keep_dims
  | Take_along_axis { value = T t; dim; indices } ->
    let locate = along_axis indices ~dim ~size:(Typed.dims t).:(dim) in
    init (Typed.type_ t) ~dims:(dims indices) ~f:(fun p -> Typed.get t (locate p))
  | Scatter_add_along_axis { value; dim; indices; size } ->
    let module F = (val floating_point value) in
    let locate = along_axis indices ~dim ~size in
    let result = Typed.create F.type_ ~dims:(Iarray.set (dims indices) dim size) F.zero in
    Typed.iteri (to_typed_exn F.type_ value) ~f:(fun p x ->
      let dest = locate p in
      Typed.set result dest (F.add (Typed.get result dest) x));
    T result
  | Unary (Neg, value) when Type.Packed.equal (type_ value) (T Int64) ->
    T (Typed.I64.map (to_typed_exn Int64 value) ~f:I64.neg)
  | Unary (kind, value) ->
    let module F = (val floating_point value) in
    let t = to_typed_exn F.type_ value in
    let rounded ~limit ~precision ~min_quantum : F.t -> F.t =
      match F.type_ with
      | Float32 -> round_fp8 ~limit ~precision ~min_quantum
      | Float | Bfloat16 | Bool | Int64 -> invalid_arg "FP8 rounding expects Float32"
    in
    let f =
      match kind with
      | Neg -> F.neg
      | Sin -> F.sin
      | Cos -> F.cos
      | Tanh -> F.tanh
      | Erf -> F.erf
      | Round_e4m3fn -> rounded ~limit:448. ~precision:4 ~min_quantum:(-9)
      | Round_e5m2 -> rounded ~limit:57_344. ~precision:3 ~min_quantum:(-16)
      | Sqrt -> F.sqrt
      | Exp -> F.exp
      | Log -> F.log
      | Sigmoid ->
        fun x ->
          if F.(x < zero)
          then (
            let y = F.exp x in
            F.(div y (add one y)))
          else F.(div one (add one (exp (neg x))))
    in
    T (Typed.map (Typed.type_ t) t ~f)
  | Binary (Eq, a, b) when Type.Packed.equal (type_ a) (T Bool) ->
    T (Typed.map2 Bool (to_typed_exn Bool a) (to_typed_exn Bool b) ~f:Bool.equal)
  | Binary (kind, a, b) when Type.Packed.equal (type_ a) (T Int64) ->
    let a = to_typed_exn Int64 a in
    let b = to_typed_exn Int64 b in
    (match kind with
     | Add -> T (Typed.I64.map2 a b ~f:I64.O.( + ))
     | Sub -> T (Typed.I64.map2 a b ~f:I64.O.( - ))
     | Mul -> T (Typed.I64.map2 a b ~f:I64.O.( * ))
     | Maximum -> T (Typed.map2 Int64 a b ~f:Int64.max)
     | Minimum -> T (Typed.map2 Int64 a b ~f:Int64.min)
     | Eq -> T (Typed.map2 Bool a b ~f:(fun x y -> Int64.equal x y))
     | Gt -> T (Typed.map2 Bool a b ~f:(fun x y -> Int64.(x > y)))
     | Lt -> T (Typed.map2 Bool a b ~f:(fun x y -> Int64.(x < y)))
     | Div -> invalid_arg "Integer division is unsupported")
  | Binary (kind, a, b) ->
    let module F = (val floating_point a) in
    let type_ = F.type_ in
    let t1 = to_typed_exn type_ a in
    let t2 = to_typed_exn type_ b in
    (match kind with
     | Add -> T (Typed.map2 type_ t1 t2 ~f:F.add)
     | Sub -> T (Typed.map2 type_ t1 t2 ~f:F.sub)
     | Mul -> T (Typed.map2 type_ t1 t2 ~f:F.mul)
     | Div -> T (Typed.map2 type_ t1 t2 ~f:F.div)
     | Maximum -> T (Typed.map2 type_ t1 t2 ~f:F.max)
     | Minimum -> T (Typed.map2 type_ t1 t2 ~f:F.min)
     | Eq -> T (Typed.map2 Bool t1 t2 ~f:F.( = ))
     | Gt -> T (Typed.map2 Bool t1 t2 ~f:F.( > ))
     | Lt -> T (Typed.map2 Bool t1 t2 ~f:F.( < )))
  | Select { mask; on_true = T on_true; on_false } ->
    let mask = to_typed_exn Bool mask in
    let type_ = Typed.type_ on_true in
    let on_false = to_typed_exn type_ on_false in
    (match Typed.num_dims mask with
     | 0 -> if Typed.item mask then T on_true else T on_false
     | _ ->
       init type_ ~dims:(Typed.dims on_true) ~f:(fun index ->
         Typed.get (if Typed.get mask index then on_true else on_false) index))
  | Matmul { lhs = T a; rhs = b; precision = _; out_type } ->
    let b = to_typed_exn (Typed.type_ a) b in
    (match Type.Packed.matmul_result_exn ~input:(T (Typed.type_ a)) ~out_type with
     | `Bfloat16_to_float32 ->
       let promote x = Typed.map Float32 x ~f:(cast_scalar (Typed.type_ x) Float32) in
       T (Typed.matmul (promote a) (promote b))
     | `Native | `Bfloat16 -> T (Typed.matmul a b))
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
  | Update_slice { base = T base; dim; start; update } ->
    let shape = Op.map op ~f:shape |> Op.infer_shape_exn in
    let size = shape.dims.:(dim) - (dims update).:(dim) + 1 in
    let offset = (clamped_indices start ~size).:(0) in
    let type_ = Typed.type_ base in
    let result = Typed.map type_ base ~f:Fn.id in
    Typed.iteri (to_typed_exn type_ update) ~f:(fun index x ->
      Typed.set result (Iarray.update index dim ~f:(( + ) offset)) x);
    T result
  | Gather { value = T t; dim; indices } ->
    let out = Op.map op ~f:shape |> Op.infer_shape_exn in
    let index = clamped_indices indices ~size:(Typed.dims t).:(dim) in
    let flat =
      select_slices t ~dim ~size:(Iarray.length index) ~index:(Iarray.get index)
    in
    T (Typed.reshape flat ~dims:out.dims)
  | Scatter_add { value; dim; indices; size = _ } ->
    index_add ~base:None ~updates:value ~dim ~indices
  | Index_add { base; updates; dim; indices } ->
    index_add ~base:(Some base) ~updates ~dim ~indices
;;

include Op.Make_operators (struct
    type nonrec t = t [@@deriving sexp_of]

    let axis_size () = 1

    let eval op =
      Option.iter (Op.index_bound op ~dims) ~f:(fun (indices, size) ->
        check_indices_exn indices ~size);
      eval_unchecked op
    ;;

    let of_float ~type_ x = of_float ~type_ x
    let indices = indices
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

(* Polar Box-Muller produces two independent draws. Keep the second in an unboxed slot and
   fill Float and Float32 arrays linearly, without building a tensor index for every
   parameter. *)
let normal ?(type_ : Type.Precision.t = Float) ?(mean = 0.) ?(std = 1.) ~dims ~rng () =
  let spare = F64.Ref.create_zero () in
  let has_spare = ref false in
  let rec sample () =
    match !has_spare with
    | true ->
      has_spare := false;
      F64.Ref.get spare
    | false ->
      let x1 = Splittable_random.float rng ~lo:(-1.) ~hi:1. in
      let x2 = Splittable_random.float rng ~lo:(-1.) ~hi:1. in
      let r2 = (x1 *. x1) +. (x2 *. x2) in
      if Float.(r2 >= 1. || r2 = 0.)
      then sample ()
      else (
        let f = Float.sqrt (-2. *. Float.log r2 /. r2) *. std in
        F64.Ref.set spare (F64.unbox ((f *. x2) +. mean));
        has_spare := true;
        F64.unbox ((f *. x1) +. mean))
  in
  match type_ with
  | Float -> T (Typed.F64.init_flat ~dims ~f:(fun _ -> sample ()))
  | Float32 -> T (Typed.F32.init_flat ~dims ~f:(fun _ -> F32.of_f64 (sample ())))
  | Bfloat16 -> init Bfloat16 ~dims ~f:(fun _ -> Bfloat16.of_float (F64.box (sample ())))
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
  let mean = mean t |> item_exn Float |> Float.round_significant ~significant_digits:12 in
  let std = std t |> item_exn Float |> Float.round_significant ~significant_digits:12 in
  print_s [%message "" (mean : float) (std : float)];
  [%expect {| ((mean 0.00264638608369) (std 0.987956644915)) |}]
;;

let%expect_test "normal keeps the draw order and consumes whole pairs for odd sizes" =
  let show type_ =
    let rng = Splittable_random.of_int 42 in
    let values = normal ~type_ ~dims:[: 1; 3 :] ~mean:1. ~std:0.02 ~rng () in
    let after = Splittable_random.int rng ~lo:0 ~hi:65_535 in
    print_s [%message (values : t) (after : int)]
  in
  show Float;
  [%expect
    {|
    ((values ((0.99974318072790769 1.0038442523559437 1.0182836662444827)))
     (after 617))
    |}];
  show Float32;
  [%expect {| ((values ((0.999743164 1.00384426 1.01828372))) (after 617)) |}];
  show Bfloat16;
  [%expect {| ((values ((1 1 1.015625))) (after 617)) |}]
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
  let primitive_backend = primitive_backend

  let copy_if_small (T (T { bigarray; mapping; dims = _; flat = _ })) ~max_bytes =
    let module B = Bigarray.Genarray in
    if B.size_in_bytes bigarray > max_bytes
    then None
    else (
      let copy = B.create (B.kind bigarray) Bigarray.c_layout (B.dims bigarray) in
      B.blit bigarray copy;
      Some (T (Typed.of_bigarray mapping copy)))
  ;;

  let to_bigarray (T { dims = _; bigarray; flat = _; mapping = Float } : float Typed.t)
    : (float, Bigarray.float64_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let to_float32_bigarray
    (T { dims = _; bigarray; flat = _; mapping = Float32 } : float32 Typed.t)
    : (float, Bigarray.float32_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let to_bfloat16_bigarray
    (T { dims = _; bigarray; flat = _; mapping = Bfloat16 } : Bfloat16.t Typed.t)
    : (int, Bigarray.int16_unsigned_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let of_bfloat16_bigarray bigarray = Typed.of_bigarray Bfloat16 bigarray

  let to_char_bigarray (T { dims = _; bigarray; flat = _; mapping = Bool } : bool Typed.t)
    : (char, Bigarray.int8_unsigned_elt, _) Bigarray.Genarray.t
    =
    bigarray
  ;;

  let to_int64_bigarray = Typed.to_int64_bigarray
  let of_int64_bigarray bigarray = Typed.of_bigarray Int64 bigarray
  let of_float_bigarray bigarray = Typed.of_bigarray Float bigarray
  let of_float32_bigarray bigarray = Typed.of_bigarray Float32 bigarray
  let of_char_bigarray bigarray = Typed.of_bigarray Bool bigarray
end
