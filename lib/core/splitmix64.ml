open! Core

(* SplitMix64, with Stafford's Mix13 finalizer. Use a zero-based linear index instead of
   mutable state so scheduling and fusion cannot affect the stream. Keep one
   implementation for eager unboxed words and both tensor backends. *)
let%template[@kind k = (value, bits64)] sample
  (type a : k)
  ~(constant : int64 -> a)
  ~(add : a -> a -> a)
  ~(mul : a -> a -> a)
  ~(logxor : a -> a -> a)
  ~(shift_right_logical : a -> int -> a)
  ~(key : a)
  ~(index : a)
  : a
  =
  let mix x n = logxor x (shift_right_logical x n) in
  let gamma = constant 0x9e37_79b9_7f4a_7c15L in
  let z = add key (mul (add index (constant 1L)) gamma) in
  let z = mul (mix z 30) (constant 0xbf58_476d_1ce4_e5b9L) in
  let z = mul (mix z 27) (constant 0x94d0_49bb_1331_11ebL) in
  mix z 31
;;
