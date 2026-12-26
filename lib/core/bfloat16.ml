open! Core

type t = int

let of_bits_exn bits =
  if bits < 0 || bits > 0xffff then invalid_arg "Bfloat16.of_bits_exn: expected 16 bits";
  bits
;;

let to_bits t = t

let of_float32 x =
  let bits = Float32.to_bits x in
  let high = Int32.shift_right_logical bits 16 |> Int32.to_int_exn in
  if Float32.is_nan x
  then high lor 0x40
  else (
    (* At a halfway point increment only if the retained low bit is odd. *)
    let low = Int32.bit_and bits 0xffffl |> Int32.to_int_exn in
    if low > 0x8000 || (low = 0x8000 && high land 1 = 1) then high + 1 else high)
;;

let to_float32 t = Float32.of_bits (Int32.shift_left (Int32.of_int_exn t) 16)
let of_float x = of_float32 (Float32.of_float x)
let to_float x = Float32.to_float (to_float32 x)
let sexp_of_t x = [%sexp_of: Float32.t] (to_float32 x)
