open! Core
open! Fox

module Wrt = struct
  type t =
    [ `Input
    | `Weight
    ]
  [@@deriving compare, hash, sexp_of]
end

(* The two matrices are X and W for the forward product, E and W for dX, and E and X for
   dW. E is the incoming cotangent. The final operand always carries the key. *)
let infer pass (operands : Shape.t iarray) =
  let valid n = n > 0 && n % 128 = 0 in
  match operands with
  | [: { type_ = lhs; dims = [: m; k :] }
     ; { type_ = rhs; dims = [: n; d :] }
     ; { type_ = key; dims = [::] }
    :]
    when Type.Packed.equal lhs (T Bfloat16)
         && Type.Packed.equal rhs (T Bfloat16)
         && Type.Packed.equal key (T Int64)
         && valid m
         && valid k
         && valid n
         && valid d ->
    let result ~rows ~columns : Shape.t Or_error.t =
      Ok { type_ = T Bfloat16; dims = [: rows; columns :] }
    in
    (match pass with
     | `Forward when k = d -> result ~rows:m ~columns:n
     | `Backward `Input when k = n -> result ~rows:m ~columns:d
     | `Backward `Weight when m = n -> result ~rows:k ~columns:d
     | `Forward | `Backward (`Input | `Weight) ->
       Or_error.error_s
         [%message "Incompatible matrix dimensions" (operands : Shape.t iarray)])
  | _ ->
    Or_error.error_s
      [%message
        "Expected two Bfloat16 matrices with positive dimensions divisible by 128 and a \
         scalar Int64 key"
          (operands : Shape.t iarray)]
;;

let pullback =
  Primitive.declare
    ~name:"Fox_quartet.linear_pullback"
    ~cost:`Product
    (module Wrt)
    ~infer:(fun wrt -> infer (`Backward wrt))
    [: Implements (Fox_jit.Primitive.backend, Quartet_linear.backward) :]
;;

let vjp () ~operands ~active ~cotangent =
  let key = operands.:(2) in
  let gradient ~wrt ~other ~active =
    if active
    then Some (Primitive.call pullback ~static:wrt ~operands:[: cotangent; other; key :])
    else None
  in
  [: gradient ~wrt:`Input ~other:operands.:(1) ~active:active.:(0)
   ; gradient ~wrt:`Weight ~other:operands.:(0) ~active:active.:(1)
   ; None
  :]
;;

let projection =
  Primitive.declare
    ~name:"Fox_quartet.linear"
    ~cost:`Product
    (module Unit)
    ~infer:(fun () -> infer `Forward)
    [: Implements (Fox_jit.Primitive.backend, Quartet_linear.forward)
     ; Primitive.vjp vjp
    :]
;;

let%fox linear
  ~(key : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ output; input ]]))
  (x : (Value.t[@shape [ tokens; input ]]))
  : (Value.t[@shape [ tokens; output ]])
  =
  Primitive.call projection ~static:() ~operands:[: x; weight; key :]
;;
