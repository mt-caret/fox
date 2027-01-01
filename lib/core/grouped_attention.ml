open! Core

type 'a projections =
  { query : 'a
  ; key : 'a
  ; value : 'a
  }
[@@deriving sexp_of, compare, hash, quickcheck]

type 'a documents =
  { starts : 'a
  ; slots_per_row : int
  }
[@@deriving sexp_of, compare, hash, quickcheck]

type 'a pass =
  | Forward
  | Tangent of 'a projections
  | Backward of
      { cotangent : 'a
      ; wrt : [ `Query | `Key | `Value ]
      }
[@@deriving sexp_of, compare, hash, quickcheck]

type 'a t =
  { inputs : 'a projections
  ; documents : 'a documents option
  ; window : int option
  ; pass : 'a pass
  }
[@@deriving sexp_of, compare, hash, quickcheck]

let map_projections { query; key; value } ~f =
  { query = f query; key = f key; value = f value }
;;

let map { inputs; documents; window; pass } ~f =
  let inputs = map_projections inputs ~f in
  let documents =
    Option.map documents ~f:(fun { starts; slots_per_row } ->
      { starts = f starts; slots_per_row })
  in
  let pass =
    match pass with
    | Forward -> Forward
    | Tangent dirs -> Tangent (map_projections dirs ~f)
    | Backward { cotangent; wrt } -> Backward { cotangent = f cotangent; wrt }
  in
  { inputs; documents; window; pass }
;;

let operands { inputs = { query; key; value }; documents; pass; window = _ } =
  let tail =
    match pass with
    | Forward -> []
    | Tangent { query; key; value } -> [ query; key; value ]
    | Backward { cotangent; wrt = _ } -> [ cotangent ]
  in
  let tail =
    match documents with
    | None -> tail
    | Some { starts; slots_per_row = _ } -> starts :: tail
  in
  query :: key :: value :: tail
;;

let infer_shape
  ({ inputs = { query; key; value }; documents; window; pass } as op : Shape.t t)
  =
  let invalid reason =
    Or_error.error_s
      [%message [%string "fused_grouped_attention: %{reason}"] (op : Shape.t t)]
  in
  match query.type_, query.dims, key.dims with
  | T Bfloat16, [: batch; time; heads; depth :], [: rows; steps; kv_heads; width :]
    when batch = rows
         && batch > 0
         && time = steps
         && time > 0
         && width = depth
         && depth > 0
         && depth <= 128
         && depth % 8 = 0
         && heads > 0
         && kv_heads > 0
         && heads % kv_heads = 0
         && Type.Packed.equal query.type_ key.type_
         && Shape.equal key value ->
    let open Or_error.Let_syntax in
    let%bind () =
      match window with
      | Some n when n <= 0 -> invalid "the window must be positive"
      | None | Some _ -> Ok ()
    in
    let%bind () =
      match documents with
      | None -> Ok ()
      | Some { starts; slots_per_row } ->
        if not (Shape.equal starts { dims = [: batch; time :]; type_ = T Bool })
        then invalid "document_starts must be Boolean [batch, time]"
        else if slots_per_row < 2 || slots_per_row > time
        then invalid "slots_per_row must be between two and time"
        else if batch > 0x7fff_ffff / time / heads / depth
        then invalid "element offsets must fit in S32"
        else Ok ()
    in
    (match pass with
     | Forward -> Ok query
     | _ when time < 2 -> invalid "use portable attention for a one-step derivative"
     | Tangent dirs
       when Shape.equal dirs.query query
            && Shape.equal dirs.key key
            && Shape.equal dirs.value value -> Ok query
     | Backward { cotangent; wrt } when Shape.equal cotangent query ->
       (match wrt with
        | `Query -> Ok query
        | `Key -> Ok key
        | `Value -> Ok value)
     | _ -> invalid "the direction must match the corresponding tensor")
  | _ ->
    invalid
      "expected nonempty Bfloat16 [batch, time, heads, depth], matching K and V, a \
       multiple of the KV heads and a depth divisible by eight up to 128"
;;
