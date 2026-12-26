open Fox_core

let%fox output (x : Value.t) : (Value.t[@shape [ 2 ]]) = x

module type Wrong_output = sig
  val%fox output : Value.t -> (Value.t[@shape [ 3 ]])
end

let%fox sharing (x : (Value.t[@shape [ n ]])) (_ : (Value.t[@shape [ n ]])) : Value.t = x

module type Wrong_sharing = sig
  val%fox sharing : (Value.t[@shape [ n ]]) -> (Value.t[@shape [ m ]]) -> Value.t
end

let%fox axes (x : (Value.t[@shape [ n; m ]])) : (Value.t[@shape [ n; m ]]) = x

module type Wrong_axes = sig
  val%fox axes : (Value.t[@shape [ n; m ]]) -> (Value.t[@shape [ m; n ]])
end

let%fox scalar (x : (Value.t[@shape []])) : Value.t = x

module type Wrong_scalar = sig
  val%fox scalar : Value.t -> Value.t
end

let%fox requirement (x : (Value.t[@shape [ n ]])) : Value.t = x [@@requires n mod 2 = 0]

module type Wrong_requirement = sig
  val%fox requirement : (Value.t[@shape [ n ]]) -> Value.t [@@requires n mod 3 = 0]
end

let%fox dimensions
  ~(rows : (int[@static]))
  ~(cols : (int[@static]))
  (x : (Value.t[@shape [ rows; cols ]]))
  : Value.t
  =
  x
;;

module type Wrong_dimensions = sig
  val%fox dimensions
    :  rows:(int[@static])
    -> cols:(int[@static])
    -> (Value.t[@shape [ cols; rows ]])
    -> Value.t
end

type t = { weights : Value.t [@shape [ features; 3 ]] } [@@deriving fox]

module type Wrong_fields = sig
  type t = { weights : Value.t [@shape [ features; 2 ]] } [@@deriving fox]
end

let%fox features (_ : t) (x : (Value.t[@shape [ features ]])) : Value.t = x

module type Wrong_features = sig
  val%fox features : t -> (Value.t[@shape [ batch ]]) -> Value.t
end

let%fox projection ((_, width) : (int * int[@static])) (x : (Value.t[@shape [ width ]]))
  : Value.t
  =
  x
;;

module type Wrong_projection = sig
  val%fox projection
    :  (int * int[@static? width, _])
    -> (Value.t[@shape [ width ]])
    -> Value.t
end

let%fox custom (x : (Value.t[@fox.spec Fox.Spec.scalar])) : Value.t = x

module type Wrong_custom = sig
  val%fox custom : (Value.t[@fox.spec Fox.Spec.value]) -> Value.t
end

let%fox prefix (x : (Value.t[@shape p @ [ n ]])) (_ : (Value.t[@shape q @ [ n ]]))
  : (Value.t[@shape p @ [ n ]])
  =
  x
;;

module type Wrong_prefix = sig
  val%fox prefix
    :  (Value.t[@shape a @ [ n ]])
    -> (Value.t[@shape b @ [ n ]])
    -> (Value.t[@shape b @ [ n ]])
end

let%fox rank (x : (Value.t[@shape p @ [ n ]])) : Value.t = x

module type Wrong_rank = sig
  val%fox rank : (Value.t[@shape [ m; n ]]) -> Value.t
end
