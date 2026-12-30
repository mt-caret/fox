open! Core
open! Ox_kernel
module X = Openxla.Op

val lower
  :  X.t
  -> cos:X.t
  -> sin:X.t
  -> eps:float
  -> query_scale:float
  -> pass:[ `Forward | `Tangent of X.t | `Backward of X.t ]
  -> X.t
