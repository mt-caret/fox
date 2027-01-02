open! Core
open! Fox_core

let%fox linear
  ~(key : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ output; input ]]))
  (x : (Value.t[@shape [ tokens; input ]]))
  : (Value.t[@shape [ tokens; output ]])
  =
  Value.For_backend.quartet_linear ~key ~weight ~pass:Forward x
;;
