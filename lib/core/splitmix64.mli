(** The shared SplitMix64 calculation for Fox's eager, JIT and Torch backends. *)

open! Core

(** [sample] computes the word at a zero-based [index]. The supplied operations implement
    wrapping 64-bit arithmetic and an unsigned right shift. *)
val%template sample
  : ('a : k).
  constant:(int64 -> 'a)
  -> add:('a -> 'a -> 'a)
  -> mul:('a -> 'a -> 'a)
  -> logxor:('a -> 'a -> 'a)
  -> shift_right_logical:('a -> int -> 'a)
  -> key:'a
  -> index:'a
  -> 'a
[@@kind k = (value, bits64)]
