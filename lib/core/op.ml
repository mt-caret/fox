open! Core

module Unary = struct
  type t =
    | Neg
    | Sin
    | Cos
    | Sqrt
    | Exp
    | Log
    | Sigmoid
  [@@deriving sexp, enumerate, compare, hash]

  let to_string t = [%sexp_of: t] t |> Sexp.to_string |> String.lowercase
end

module Binary = struct
  type t =
    | Add
    | Sub
    | Mul
    | Div
    | Eq
    | Gt
    | Lt
  [@@deriving sexp, enumerate, compare, hash]

  let to_string t = [%sexp_of: t] t |> Sexp.to_string |> String.lowercase
end

type 'value t =
  | Unary of Unary.t * 'value
  | Binary of Binary.t * 'value * 'value
  | Matmul of 'value * 'value
  | Transpose of 'value
  | Permute of
      { value : 'value
      ; axes : int iarray
      }
  | Sum of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Broadcast of
      { value : 'value
      ; dims : int iarray
      }
  | Reshape of
      { value : 'value
      ; dims : int iarray
      }
[@@deriving sexp_of, compare, hash, variants]

let map t ~f =
  match t with
  | Unary (kind, a) -> Unary (kind, f a)
  | Binary (kind, a, b) -> Binary (kind, f a, f b)
  | Matmul (a, b) -> Matmul (f a, f b)
  | Transpose a -> Transpose (f a)
  | Permute { value; axes } -> Permute { value = f value; axes }
  | Sum { value; dims; keep_dims } -> Sum { value = f value; dims; keep_dims }
  | Broadcast { value; dims } -> Broadcast { value = f value; dims }
  | Reshape { value; dims } -> Reshape { value = f value; dims }
;;

let to_list = function
  | Unary (_, a) -> [ a ]
  | Binary (_, a, b) -> [ a; b ]
  | Matmul (a, b) -> [ a; b ]
  | Transpose a -> [ a ]
  | Permute { value; axes = _ } -> [ value ]
  | Sum { value; dims = _; keep_dims = _ } -> [ value ]
  | Broadcast { value; dims = _ } -> [ value ]
  | Reshape { value; dims = _ } -> [ value ]
;;

let eval (type a) (module M : Operators_intf.S with type t = a) (t : a t) =
  match t with
  | Unary (kind, a) ->
    let f =
      match kind with
      | Neg -> M.neg
      | Sin -> M.sin
      | Cos -> M.cos
      | Sqrt -> M.sqrt
      | Exp -> M.exp
      | Log -> M.log
      | Sigmoid -> M.sigmoid
    in
    f a
  | Binary (kind, a, b) ->
    let f =
      match kind with
      | Add -> M.add
      | Sub -> M.sub
      | Mul -> M.mul
      | Div -> M.div
      | Eq -> M.eq
      | Gt -> M.gt
      | Lt -> M.lt
    in
    f a b
  | Matmul (a, b) -> M.matmul a b
  | Transpose a -> M.transpose a
  | Permute { value; axes } -> M.permute value ~axes
  | Sum { value; dims; keep_dims } -> M.sum value ~dims ~keep_dims
  | Broadcast { value; dims } -> M.broadcast value ~dims
  | Reshape { value; dims } -> M.reshape value ~dims
;;

let to_string t ~f =
  match t with
  | Unary (kind, a) -> [%string "%{kind#Unary} %{f a}"]
  | Binary (kind, a, b) -> [%string "%{kind#Binary} %{f a} %{f b}"]
  | Matmul (a, b) -> [%string "matmul %{f a} %{f b}"]
  | Transpose a -> [%string "transpose %{f a}"]
  | Permute { value; axes } ->
    let axes =
      Iarray.to_list axes |> List.map ~f:Int.to_string |> String.concat ~sep:", "
    in
    [%string "permute %{f value} axes=[%{axes}]"]
  | Sum { value; dims; keep_dims } ->
    let dims =
      match dims with
      | `All -> "all"
      | `Just dims ->
        let dims =
          Nonempty_list.to_list dims
          |> List.map ~f:Int.to_string
          |> String.concat ~sep:", "
        in
        [%string "[%{dims}]"]
    in
    [%string "sum %{f value} dims=%{dims} keep_dims=%{keep_dims#Bool}"]
  | Broadcast { value; dims } ->
    let dims =
      Iarray.to_list dims |> List.map ~f:Int.to_string |> String.concat ~sep:", "
    in
    [%string "broadcast %{f value} dims=[%{dims}]"]
  | Reshape { value; dims } ->
    let dims =
      Iarray.to_list dims |> List.map ~f:Int.to_string |> String.concat ~sep:", "
    in
    [%string "reshape %{f value} dims=[%{dims}]"]
;;

let transpose_axes ~rank =
  if rank < 2 then invalid_arg "transpose requires at least two axes";
  Iarray.init rank ~f:(fun i ->
    if i = rank - 2 then rank - 1 else if i = rank - 1 then rank - 2 else i)
;;

let inverse_permutation_exn axes =
  Iarray.create ~len:(Iarray.length axes) (-1) ~mutate:(fun inverse ->
    for i = 0 to Iarray.length axes - 1 do
      let axis = axes.:(i) in
      if inverse.(axis) <> -1 then invalid_arg "duplicate axis in permutation";
      inverse.(axis) <- i
    done)
;;

let infer_shape (t : Shape.t t) : Shape.t Or_error.t =
  match t with
  | Unary ((Neg | Sin | Cos | Sqrt | Exp | Log | Sigmoid), { dims; type_ }) ->
    (match type_ with
     | T Float -> Ok { dims; type_ }
     | T Bool ->
       Or_error.error_s
         [%message "infer_shape: Unary: Bool not supported" ~op:(t : Shape.t t)])
  | Binary
      ( ((Add | Sub | Mul | Div | Eq | Gt | Lt) as binary_op)
      , { dims = dims1; type_ = type1 }
      , { dims = dims2; type_ = type2 } ) ->
    let%map.Or_error () =
      if [%equal: int iarray] dims1 dims2
      then Ok ()
      else Or_error.error_s [%message "infer_dims: dims mismatch" ~op:(t : Shape.t t)]
    and () =
      match binary_op, type1, type2 with
      | (Add | Sub | Mul | Div | Eq | Gt | Lt), T Float, T Float -> Ok ()
      | Eq, T Bool, T Bool -> Ok ()
      | _, _, _ ->
        Or_error.error_s
          [%message "infer_shape: Binary: type mismatch" ~op:(t : Shape.t t)]
    in
    { Shape.dims = dims1
    ; type_ =
        (match binary_op with
         | Add | Sub | Mul | Div -> T Float
         | Eq | Gt | Lt -> T Bool)
    }
  | Matmul ({ dims = dims1; type_ = type1 }, { dims = dims2; type_ = type2 }) ->
    let%bind.Or_error () =
      match type1, type2 with
      | T Float, T Float -> Ok ()
      | _, _ ->
        Or_error.error_s
          [%message "infer_shape: Matmul: type mismatch" ~op:(t : Shape.t t)]
    in
    let dim_mismatch () =
      Or_error.error_s [%message "infer_dims: Matmul: dims mismatch" ~op:(t : Shape.t t)]
    in
    let%map.Or_error dims =
      match dims1, dims2 with
      | [: n; m :], [: m' :] -> if m <> m' then dim_mismatch () else Ok [: n :]
      | [: n; m :], [: m'; k :] -> if m <> m' then dim_mismatch () else Ok [: n; k :]
      | _ ->
        Or_error.error_s
          [%message
            "infer_dims: Matmul: unsupported matmul dimensions" ~op:(t : Shape.t t)]
    in
    { Shape.dims; type_ = T Float }
  | Transpose { dims; type_ } ->
    let rank = Iarray.length dims in
    if rank < 2
    then
      Or_error.error_s
        [%message
          "infer_dims: Transpose: unsupported transpose dimensions" ~op:(t : Shape.t t)]
    else Ok { dims = Iarray.map (transpose_axes ~rank) ~f:(Iarray.get dims); type_ }
  | Permute { value = { dims; type_ }; axes } ->
    if [%equal: int iarray]
         (Iarray.sort axes ~compare:Int.compare)
         (Iarray.init (Iarray.length dims) ~f:Fn.id)
    then Ok { dims = Iarray.map axes ~f:(Iarray.get dims); type_ }
    else
      Or_error.error_s
        [%message "infer_dims: Permute: invalid permutation" ~op:(t : Shape.t t)]
  | Sum { value = { dims; type_ }; dims = dims_to_sum; keep_dims } ->
    let%bind.Or_error () =
      match type_ with
      | T Float -> Ok ()
      | T Bool ->
        Or_error.error_s
          [%message "infer_shape: Sum: Bool not supported" ~op:(t : Shape.t t)]
    in
    let%map.Or_error dims =
      match dims_to_sum with
      | `All -> Ok (if keep_dims then Iarray.map dims ~f:(fun _ -> 1) else [::])
      | `Just dims_to_sum ->
        let dims_length = Iarray.length dims in
        (* Validate bounds, then normalize negative dims, then reject duplicates - the
           duplicate check must run *after* normalization so that sign-aliased dims (e.g.
           0 and -rank on the same axis) are caught, not just literal repeats. *)
        let%bind.Or_error () =
          match
            Nonempty_list.for_all dims_to_sum ~f:(fun dim ->
              dim < dims_length && dims_length + dim >= 0)
          with
          | true -> Ok ()
          | false ->
            Or_error.error_s
              [%message "infer_dims: dims out of bounds" ~op:(t : Shape.t t)]
        in
        let normalized_dims =
          Nonempty_list.map dims_to_sum ~f:(fun dim ->
            if dim < 0 then dims_length + dim else dim)
        in
        let%map.Or_error () =
          if Nonempty_list.to_list normalized_dims
             |> List.contains_dup ~compare:Int.compare
          then
            Or_error.error_s
              [%message
                "infer_dims: Sum: duplicate reduction dimension" ~op:(t : Shape.t t)]
          else Ok ()
        in
        let dims_to_sum = Nonempty_list.to_list normalized_dims |> Int.Set.of_list in
        if keep_dims
        then
          Iarray.mapi dims ~f:(fun index dim ->
            if Set.mem dims_to_sum index then 1 else dim)
        else Iarray.filteri dims ~f:(fun index _dim -> not (Set.mem dims_to_sum index))
    in
    { Shape.dims; type_ = T Float }
  | Broadcast { value = { dims = from_dims; type_ }; dims = to_dims } ->
    let%bind.Or_error () =
      if Iarray.for_all to_dims ~f:Int.is_positive
      then Ok ()
      else
        Or_error.error_s
          [%message "infer_dims: dims must be positive" ~op:(t : Shape.t t)]
    in
    let%bind.Or_error () =
      if Iarray.length to_dims >= Iarray.length from_dims
      then Ok ()
      else
        Or_error.error_s
          [%message "infer_dims: can't broadcast to a larger rank" ~op:(t : Shape.t t)]
    in
    let%bind.Or_error () =
      let dims_padding_length = Iarray.length to_dims - Iarray.length from_dims in
      let padded_from_dims =
        Iarray.append (Iarray.init dims_padding_length ~f:(fun _ -> 1)) from_dims
      in
      if Iarray.zip_exn padded_from_dims to_dims
         |> Iarray.for_all ~f:(fun (from, to_) -> to_ = from || from = 1)
      then Ok ()
      else Or_error.error_s [%message "infer_dims: can't broadcast" ~op:(t : Shape.t t)]
    in
    Ok { Shape.dims = to_dims; type_ }
  | Reshape { value = { dims = from_dims; type_ }; dims = to_dims } ->
    let from_dims_elements = Iarray.fold from_dims ~init:1 ~f:( * ) in
    let%map.Or_error dims =
      match Iarray.count to_dims ~f:(fun dim -> dim = -1) with
      | 0 ->
        let to_dims_elements = Iarray.fold to_dims ~init:1 ~f:( * ) in
        if from_dims_elements <> to_dims_elements
        then Or_error.error_s [%message "infer_dims: can't reshape" ~op:(t : Shape.t t)]
        else Ok to_dims
      | 1 ->
        let length_without_unknown_dim =
          Iarray.filter to_dims ~f:(fun dim -> dim <> -1) |> Iarray.fold ~init:1 ~f:( * )
        in
        (match from_dims_elements % length_without_unknown_dim with
         | 0 ->
           let dims =
             Iarray.map to_dims ~f:(fun dim ->
               if dim = -1 then from_dims_elements / length_without_unknown_dim else dim)
           in
           Ok dims
         | _ ->
           Or_error.error_s
             [%message "infer_dims: no valid implicit dimension" ~op:(t : Shape.t t)])
      | _ ->
        Or_error.error_s
          [%message "infer_dims: more than one -1 in dims" ~op:(t : Shape.t t)]
    in
    { Shape.dims; type_ }
;;

let infer_shape_exn t = infer_shape t |> ok_exn

module Make_operators (M : sig
    type 'a op := 'a t
    type t [@@deriving sexp_of]

    val of_float : float -> t
    val eval : t op -> t
    val shape : t -> Shape.t
  end) : Operators_intf.S with type t := M.t = struct
  let eval t =
    let inferred_out_shape = map t ~f:M.shape |> infer_shape_exn in
    let out = M.eval t in
    [%test_result: Shape.t]
      (M.shape out)
      ~expect:inferred_out_shape
      ~message:"[Op.infer_dims] dims mismatch with actual dims";
    out
  ;;

  let neg a = eval (Unary (Neg, a))
  let sin a = eval (Unary (Sin, a))
  let cos a = eval (Unary (Cos, a))
  let sqrt a = eval (Unary (Sqrt, a))
  let exp a = eval (Unary (Exp, a))
  let log a = eval (Unary (Log, a))
  let sigmoid a = eval (Unary (Sigmoid, a))
  let add a b = eval (Binary (Add, a, b))
  let sub a b = eval (Binary (Sub, a, b))
  let mul a b = eval (Binary (Mul, a, b))
  let div a b = eval (Binary (Div, a, b))
  let eq a b = eval (Binary (Eq, a, b))
  let gt a b = eval (Binary (Gt, a, b))
  let lt a b = eval (Binary (Lt, a, b))
  let matmul a b = eval (Matmul (a, b))
  let transpose a = eval (Transpose a)
  let permute value ~axes = eval (Permute { value; axes })

  let sum ?(dims = `All) ?(keep_dims = false) value =
    eval (Sum { value; dims; keep_dims })
  ;;

  let broadcast value ~dims = eval (Broadcast { value; dims })
  let reshape value ~dims = eval (Reshape { value; dims })

  module O = struct
    let ( ~- ) = neg
    let ( + ) = add
    let ( - ) = sub
    let ( * ) = mul
    let ( / ) = div
    let ( = ) = eq
    let ( > ) = gt
    let ( < ) = lt
  end

  let dims value = M.shape value |> Shape.dims
  let scale value float = O.(value * broadcast (M.of_float float) ~dims:(dims value))
  let length value = Iarray.fold (dims value) ~init:1 ~f:( * )

  let mean ?dims:over_dims ?keep_dims value =
    let sum = sum ?dims:over_dims ?keep_dims value in
    let reduction_factor = length value / length sum |> Int.to_float |> M.of_float in
    O.(sum / broadcast reduction_factor ~dims:(dims sum))
  ;;

  let var ?dims:over_dims ?keep_dims ?(correction = true) value =
    let mean =
      mean ?dims:over_dims ~keep_dims:true value |> broadcast ~dims:(dims value)
    in
    let diff = O.(value - mean) in
    let diff_squared = O.(diff * diff) in
    let sum = sum ?dims:over_dims ?keep_dims diff_squared in
    let reduction_factor = length value / length sum in
    let reduction_factor =
      (if correction then reduction_factor - 1 else reduction_factor)
      |> Int.to_float
      |> M.of_float
    in
    O.(sum / broadcast reduction_factor ~dims:(dims sum))
  ;;

  let std ?dims ?keep_dims ?correction value =
    var ?dims ?keep_dims ?correction value |> sqrt
  ;;

  (* TODO: subtract max to avoid overflow *)
  let softmax ~dim value =
    let exp_value = exp value in
    let sum_exp_value =
      sum exp_value ~dims:(`Just [ dim ]) ~keep_dims:true |> broadcast ~dims:(dims value)
    in
    O.(exp_value / sum_exp_value)
  ;;
end
