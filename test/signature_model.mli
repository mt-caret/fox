open Fox_core

type t [@@deriving fox]

val create : Value.t -> t
val weights : t -> Value.t

val%fox run : (t -> x:(Value.t[@shape [ batch; features ]]) -> Value.t[@shape [ batch ]])

val%fox loss
  :  t
  -> x:(Value.t[@shape [ batch; features ]])
  -> (Value.t[@shape [ batch ]])
  -> (Value.t[@shape []])

val%fox chunk
  :  size:(int[@static])
  -> (Value.t[@shape [ n ]])
  -> (Value.t[@shape [ n / size; size ]])
[@@requires size > 0 && n mod size = 0]

val%fox scale
  :  (int[@static factor])
  -> (Value.t[@shape [ n ]])
  -> (Value.t[@shape [ n ]])
[@@requires n = factor]

val%fox swap
  :  (left:(Value.t[@shape [ a ]]) * right:(Value.t[@shape [ b ]]))
  -> (Value.t[@shape [ b ]]) * (Value.t[@shape [ a ]])

val%fox reshape
  :  dims:(int * int[@static? height, width])
  -> (Value.t[@shape [ height * width ]])
  -> (Value.t[@shape [ height; width ]])

val%fox linear
  :  h:(Value.t[@shape [ inputs; outputs ]])
  -> b:(Value.t[@shape [ outputs ]])
  -> (Value.t[@shape prefix @ [ inputs ]])
  -> (Value.t[@shape prefix @ [ outputs ]])

val%fox weighted_sum
  :  ?size:(int[@static])
  -> (int[@static])
  -> ?weights:(Value.t[@shape [ length ]])
  -> (Value.t[@shape [ length ]])
  -> (Value.t[@shape []])
[@@requires length = size]
