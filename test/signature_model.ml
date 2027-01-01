open Fox_core

type t = { w : Value.t [@shape [ features ]] } [@@deriving fox]

let create w = { w }
let weights { w } = w

let%fox run ({ w } : t) ~(x : (Value.t[@shape [ batch; features ]]))
  : (Value.t[@shape [ batch ]])
  =
  Value.matmul x w
;;

let%fox loss
  (model : t)
  ~(x : (Value.t[@shape [ batch; features ]]))
  (y : (Value.t[@shape [ batch ]]))
  : (Value.t[@shape []])
  =
  let diff = Value.sub ((run [@fox]) model ~x) y in
  Value.sum (Value.mul diff diff)
;;

let%fox chunk ~size:(width : (int[@static])) (x : (Value.t[@shape [ length ]]))
  : (Value.t[@shape [ length / width; width ]])
  =
  Value.reshape x ~dims:[: -1; width :]
[@@requires width > 0 && length mod width = 0]
;;

let%fox scale (k : (int[@static])) (x : (Value.t[@shape [ length ]]))
  : (Value.t[@shape [ length ]])
  =
  Value.scale x (float_of_int k)
[@@requires length = k]
;;

let%fox swap
  ((~left, ~right) : left:(Value.t[@shape [ n ]]) * right:(Value.t[@shape [ m ]]))
  : (Value.t[@shape [ m ]]) * (Value.t[@shape [ n ]])
  =
  right, left
;;

let%fox reshape ~dims:((h, w) : (int * int[@static])) (v : (Value.t[@shape [ h * w ]]))
  : (Value.t[@shape [ h; w ]])
  =
  Value.reshape v ~dims:[: h; w :]
;;

let%fox linear
  ~(h : (Value.t[@shape [ k; n ]]))
  ~(b : (Value.t[@shape [ n ]]))
  (x : (Value.t[@shape axes @ [ k ]]))
  : (Value.t[@shape axes @ [ n ]])
  =
  let y : (Value.t[@shape axes @ [ n ]]) = Value.matmul x h in
  Value.add y (Value.broadcast b ~dims:(Value.dims y))
;;

let%fox weighted_sum
  ?(size : (int[@static]) = 2)
  (factor : (int[@static]))
  ?(weights : (Value.t[@shape [ n ]]) option)
  (x : (Value.t[@shape [ n ]]))
  : (Value.t[@shape []])
  =
  let y =
    match weights with
    | None -> x
    | Some w -> Value.mul w x
  in
  Value.scale (Value.sum y) (float_of_int factor)
[@@requires n = size]
;;
