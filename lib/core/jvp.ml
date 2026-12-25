open! Core

module Dual_number = struct
  type t =
    { primal : Value.t
    ; tangent : Value.t option
    ; id : Id.t
    }
  [@@deriving sexp_of, fields ~getters]

  let type_id = Type_equal.Id.create ~name:"Dual_number" [%sexp_of: t]
  let to_value t : Value.t = Value.create ~value:t ~type_id ~shape:(Value.shape t.primal)
end

type t = { id : Id.t }

let create () = { id = Id.create () }

let zero_tangent ({ dims; type_ } : Shape.t) =
  Tensor.Typed.create (Type.Packed.float_exn type_) ~dims 0. |> Value.of_typed_tensor
;;

let dual_number t ~primal ~tangent : Dual_number.t =
  Option.iter tangent ~f:(fun tangent ->
    match Value.type_ primal with
    | T Float | T Float32 ->
      [%test_eq: Shape.t] (Value.shape primal) (Value.shape tangent)
    | T Bool | T Int64 -> invalid_arg "Fox.jvp: only float inputs have tangents");
  { primal; tangent; id = t.id }
;;

let lift t value : Dual_number.t =
  let zeros () =
    (* A captured traced input can be as large as an entire batch. Materialize its zero
       tangent in the program instead of uploading another batch of zeros. *)
    let dims = Value.dims value in
    match Value.coerce value ~type_id:Expr.Var.type_id with
    | Some _ when not (Iarray.mem dims 0 ~equal:Int.equal) ->
      Value.broadcast (Value.scalar_like value 0.) ~dims
    | _ -> zero_tangent (Value.shape value)
  in
  match Value.coerce value ~type_id:Dual_number.type_id with
  | Some x when Id.equal t.id x.id -> x
  | Some _ | None ->
    (match Value.type_ value with
     | T Float | T Float32 -> dual_number t ~primal:value ~tangent:(Some (zeros ()))
     | T Bool | T Int64 -> dual_number t ~primal:value ~tangent:None)
;;

(* Empty outputs have a constant tangent. Avoid broadcasting the scalar weights and the
   zeros used by the transpose into a zero-length dimension. *)
let masked_tangent a b ~f =
  Option.map2 a b ~f:(fun da db ->
    let dims = Value.dims da in
    if Iarray.mem dims 0 ~equal:Int.equal then zero_tangent (Value.shape da) else f da db)
;;

let extremum_tangent ~input ~primal ~dims ~keep_dims tangent =
  let input_dims = Value.dims input in
  if Iarray.mem input_dims 0 ~equal:Int.equal
  then zero_tangent (Value.shape primal)
  else (
    let kept =
      match keep_dims with
      | true -> primal
      | false ->
        let shape =
          Op.infer_shape_exn (Sum { value = Value.shape input; dims; keep_dims = true })
        in
        Value.reshape primal ~dims:(Shape.dims shape)
    in
    (* Count ties over all reduced axes together. Sequential per-axis averages would give
       unequal weights when slices have different numbers of ties. *)
    let mask = Value.eq input (Value.broadcast kept ~dims:input_dims) in
    let fill x = Value.broadcast (Value.scalar_like input x) ~dims:input_dims in
    let zero = fill 0. in
    let selected on_true = Value.select ~mask ~on_true ~on_false:zero in
    (* Divide before summing so large finite tied tangents need not overflow. *)
    let count =
      selected (fill 1.)
      |> Value.sum ~dims ~keep_dims:true
      |> Value.broadcast ~dims:input_dims
    in
    Value.div (selected tangent) count |> Value.sum ~dims ~keep_dims)
;;

let handle t ~f =
  Fox_effect.handle ~f ~handle:(fun op ->
    let result =
      match Op.map op ~f:(lift t) with
      | Unary (Neg, a) ->
        dual_number
          t
          ~primal:Value.O.(-a.primal)
          ~tangent:(Option.map a.tangent ~f:Value.neg)
      | Unary (Sin, a) ->
        dual_number
          t
          ~primal:(Value.sin a.primal)
          ~tangent:
            (Option.map a.tangent ~f:(fun tangent ->
               Value.O.(Value.cos a.primal * tangent)))
      | Unary (Cos, a) ->
        dual_number
          t
          ~primal:(Value.cos a.primal)
          ~tangent:
            (Option.map a.tangent ~f:(fun tangent ->
               Value.O.(-Value.sin a.primal * tangent)))
      | Unary (Sqrt, a) ->
        dual_number
          t
          ~primal:(Value.sqrt a.primal)
          ~tangent:
            (Option.map a.tangent ~f:(fun tangent ->
               Value.div tangent (Value.scale (Value.sqrt a.primal) 2.)))
      | Unary (Exp, a) ->
        dual_number
          t
          ~primal:(Value.exp a.primal)
          ~tangent:
            (Option.map a.tangent ~f:(fun tangent ->
               Value.O.(Value.exp a.primal * tangent)))
      | Unary (Log, a) ->
        dual_number
          t
          ~primal:(Value.log a.primal)
          ~tangent:(Option.map a.tangent ~f:(fun tangent -> Value.div tangent a.primal))
      | Unary (Sigmoid, a) ->
        dual_number
          t
          ~primal:(Value.sigmoid a.primal)
          ~tangent:
            (Option.map a.tangent ~f:(fun tangent ->
               Value.O.(
                 Value.sigmoid a.primal
                 * ((Value.scalar_like a.primal 1.
                     |> Value.broadcast ~dims:(Value.dims a.primal))
                    - Value.sigmoid a.primal)
                 * tangent)))
      | Binary (Add, a, b) ->
        dual_number
          t
          ~primal:Value.O.(a.primal + b.primal)
          ~tangent:
            (Option.map2 a.tangent b.tangent ~f:(fun a_tangent b_tangent ->
               Value.O.(a_tangent + b_tangent)))
      | Binary (Sub, a, b) ->
        dual_number
          t
          ~primal:Value.O.(a.primal - b.primal)
          ~tangent:
            (Option.map2 a.tangent b.tangent ~f:(fun a_tangent b_tangent ->
               Value.O.(a_tangent - b_tangent)))
      | Binary (Mul, a, b) ->
        dual_number
          t
          ~primal:Value.O.(a.primal * b.primal)
          ~tangent:
            (Option.map2 a.tangent b.tangent ~f:(fun a_tangent b_tangent ->
               Value.O.((a_tangent * b.primal) + (a.primal * b_tangent))))
      | Binary (Div, a, b) ->
        dual_number
          t
          ~primal:Value.O.(a.primal / b.primal)
          ~tangent:
            (Option.map2 a.tangent b.tangent ~f:(fun a_tangent b_tangent ->
               Value.O.(
                 ((a_tangent * b.primal) - (a.primal * b_tangent)) / (b.primal * b.primal))))
      | Binary (((Maximum | Minimum) as kind), a, b) ->
        let primal = Op.eval (module Value) (Binary (kind, a.primal, b.primal)) in
        dual_number
          t
          ~primal
          ~tangent:
            (masked_tangent a.tangent b.tangent ~f:(fun da db ->
               Value.select
                 ~mask:(Value.eq a.primal b.primal)
                 ~on_true:(Value.add (Value.scale da 0.5) (Value.scale db 0.5))
                 ~on_false:
                   (Value.select
                      ~mask:(Value.eq primal a.primal)
                      ~on_true:da
                      ~on_false:db)))
      | Binary (Eq, a, b) ->
        dual_number t ~primal:Value.O.(a.primal = b.primal) ~tangent:None
      | Binary (Gt, a, b) ->
        dual_number t ~primal:Value.O.(a.primal > b.primal) ~tangent:None
      | Binary (Lt, a, b) ->
        dual_number t ~primal:Value.O.(a.primal < b.primal) ~tangent:None
      | Select { mask; on_true; on_false } ->
        let select on_true on_false = Value.select ~mask:mask.primal ~on_true ~on_false in
        dual_number
          t
          ~primal:(select on_true.primal on_false.primal)
          ~tangent:(masked_tangent on_true.tangent on_false.tangent ~f:select)
      | Matmul (a, b) ->
        dual_number
          t
          ~primal:(Value.matmul a.primal b.primal)
          ~tangent:
            (Option.map2 a.tangent b.tangent ~f:(fun a_tangent b_tangent ->
               Value.O.(Value.matmul a_tangent b.primal + Value.matmul a.primal b_tangent)))
      | Transpose a ->
        dual_number
          t
          ~primal:(Value.transpose a.primal)
          ~tangent:(Option.map a.tangent ~f:Value.transpose)
      | Permute { value; axes } ->
        dual_number
          t
          ~primal:(Value.permute value.primal ~axes)
          ~tangent:(Option.map value.tangent ~f:(Value.permute ~axes))
      | Sum { value; dims; keep_dims } ->
        dual_number
          t
          ~primal:(Value.sum ~dims ~keep_dims value.primal)
          ~tangent:(Option.map value.tangent ~f:(Value.sum ~dims ~keep_dims))
      | (Max { value; dims; keep_dims } | Min { value; dims; keep_dims }) as op ->
        let primal = Op.map op ~f:Dual_number.primal |> Op.eval (module Value) in
        dual_number
          t
          ~primal
          ~tangent:
            (Option.map
               value.tangent
               ~f:(extremum_tangent ~input:value.primal ~primal ~dims ~keep_dims))
      | Broadcast { value; dims } ->
        dual_number
          t
          ~primal:(Value.broadcast ~dims value.primal)
          ~tangent:(Option.map value.tangent ~f:(Value.broadcast ~dims))
      | Reshape { value; dims } ->
        dual_number
          t
          ~primal:(Value.reshape value.primal ~dims)
          ~tangent:(Option.map value.tangent ~f:(Value.reshape ~dims))
      | Slice { value; dim; start; stop } ->
        dual_number
          t
          ~primal:(Value.slice value.primal ~dim ~start ~stop)
          ~tangent:(Option.map value.tangent ~f:(Value.slice ~dim ~start ~stop))
      | Concat { values; dim } ->
        dual_number
          t
          ~primal:(Value.concat (Nonempty_list.map values ~f:Dual_number.primal) ~dim)
          ~tangent:
            (Nonempty_list.map values ~f:Dual_number.tangent
             |> Nonempty_list.option_all
             |> Option.map ~f:(Value.concat ~dim))
      | Gather { value; dim; indices } ->
        let gather = Value.gather ~dim ~indices:indices.primal in
        dual_number
          t
          ~primal:(gather value.primal)
          ~tangent:(Option.map value.tangent ~f:gather)
      | Scatter_add { value; dim; indices; size } ->
        let scatter_add = Value.scatter_add ~dim ~indices:indices.primal ~size in
        dual_number
          t
          ~primal:(scatter_add value.primal)
          ~tangent:(Option.map value.tangent ~f:scatter_add)
    in
    Dual_number.to_value result)
;;
