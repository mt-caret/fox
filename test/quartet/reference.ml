(* Independent host computation. Keep all matrices decoded and use scalar arithmetic,
   including for the random rotations and both transposes. *)
open! Core
open! Ox
open! Fox_core

let f32 x = Float32.to_float (Float32.of_float x)
let bf16 x = Bfloat16.to_float (Bfloat16.of_float x)
let safe x = if Float.equal x 0. then 1. else x
let init ~rows ~cols ~f = Array.init rows ~f:(fun i -> Array.init cols ~f:(f i))

let array value =
  let t = Value.to_typed_tensor_exn Bfloat16 value in
  let dims = Value.dims value in
  init ~rows:dims.:(0) ~cols:dims.:(1) ~f:(fun i j ->
    Bfloat16.to_float (Tensor.Typed.get t [: i; j :]))
;;

let transpose a =
  init ~rows:(Array.length a.(0)) ~cols:(Array.length a) ~f:(fun i j -> a.(j).(i))
;;

let dot ~lhs ~rhs =
  let acc = ref 0. in
  Array.iter2_exn lhs rhs ~f:(fun a b -> acc := !acc +. (a *. b));
  !acc
;;

let product ~lhs ~rhs =
  Array.map lhs ~f:(fun x -> Array.map rhs ~f:(fun y -> bf16 (dot ~lhs:x ~rhs:y)))
;;

let maximum a = Array.fold a ~init:0. ~f:(fun acc x -> Float.max acc (Float.abs x))

(* For each exponent, round on the fixed-point grid, including the subnormal interval at
   the bottom of the range. *)
let spacing x ~fraction =
  let _, exponent = Stdlib.Float.frexp x in
  Stdlib.Float.ldexp 1. (exponent - 1 - fraction)
;;

let e2m1 x =
  let step = Float.max 0.5 (spacing x ~fraction:1) in
  let z = Float.round_nearest_half_to_even (x /. step) *. step in
  Float.clamp_exn z ~min:(-6.) ~max:6.
;;

let e4m3 ?noise x =
  let step = Float.max (1. /. 512.) (spacing x ~fraction:3) in
  let z = x /. step in
  let rounded =
    match noise with
    | Some noise when Float.(x >= 1. /. 64.) ->
      let whole = Float.round_down z in
      if Float.(z -. whole > noise) then whole +. 1. else whole
    | Some _ | None -> Float.round_nearest_half_to_even z
  in
  Float.min 448. (rounded *. step)
;;

let groups row ~f =
  Array.init (Array.length row / 16) ~f:(fun i -> f (Array.sub row ~pos:(16 * i) ~len:16))
;;

let quantize a =
  let global = safe (f32 (maximum (Array.map a ~f:maximum) *. f32 (1. /. 1536.))) in
  let block x =
    let candidate limit =
      let scale = e4m3 (f32 (f32 (maximum x *. f32 (1. /. limit)) /. global)) in
      let scale = f32 (scale *. global) in
      let y = Array.map x ~f:(fun z -> e2m1 (f32 (z /. safe scale)) *. scale) in
      let diff = Array.map2_exn x y ~f:( -. ) in
      y, dot ~lhs:diff ~rhs:diff
    in
    let six, e6 = candidate 6. in
    let four, e4 = candidate 4. in
    if Float.(e4 < e6) then four else six
  in
  Array.map a ~f:(fun row -> Array.concat_map (groups row ~f:block) ~f:Fn.id)
;;

let sample ~key index =
  Private.Splitmix64.sample
    ~constant:Fn.id
    ~add:(fun x y -> Int64.(x + y))
    ~mul:(fun x y -> Int64.(x * y))
    ~logxor:(fun x y -> Int64.bit_xor x y)
    ~shift_right_logical:(fun x y -> Int64.shift_right_logical x y)
    ~key
    ~index:(Int64.of_int index)
;;

let rotated ~key a =
  let draw = sample ~key:(sample ~key 0) in
  let c = bf16 (1. /. Float.sqrt 128.) in
  let signs = Array.init 128 ~f:(fun i -> if Int64.(draw i < 0L) then -.c else c) in
  Array.map a ~f:(fun row ->
    Array.init (Array.length row) ~f:(fun j ->
      let sum = ref 0. in
      for i = 0 to 127 do
        let x = row.((j / 128 * 128) + i) *. signs.(i) in
        sum := if Int.popcount (i land j) % 2 = 0 then !sum +. x else !sum -. x
      done;
      f32 !sum))
;;

let eden ~key ~stream a =
  let block x =
    let limit = f32 (maximum x *. f32 (17. /. 16. *. 0.93 /. 6.)) in
    let step = spacing limit ~fraction:4 in
    let scale = Float.round_down (limit /. step) *. step in
    let y = Array.map x ~f:(fun v -> e2m1 (f32 (v /. safe scale))) in
    let xy = dot ~lhs:x ~rhs:y in
    y, if Float.equal xy 0. then 0. else bf16 (dot ~lhs:x ~rhs:x /. xy)
  in
  let blocks = Array.map (rotated ~key a) ~f:(groups ~f:block) in
  let global =
    Array.map blocks ~f:(fun row -> maximum (Array.map row ~f:snd)) |> maximum
  in
  let global = safe (global /. 256.) in
  let draw = sample ~key:(sample ~key stream) in
  Array.mapi blocks ~f:(fun i row ->
    Array.concat_mapi row ~f:(fun j (values, scale) ->
      let word = draw ((i * Array.length row) + j) |> Int64.to_int_trunc in
      let noise = Float.of_int ((word lsr 4) land 0xffff) /. 65536. in
      let scale = e4m3 ~noise (f32 (scale /. global)) *. global in
      Array.map values ~f:(( *. ) scale)))
;;

let products ~key ~weight ~cotangent input =
  let w = quantize (array weight) in
  let x = quantize (array input) in
  let dy = array cotangent in
  let saved a = Array.map a ~f:(Array.map ~f:bf16) |> transpose in
  let quantize = eden ~key in
  let value = product ~lhs:x ~rhs:w in
  let dx = product ~lhs:(quantize ~stream:1 dy) ~rhs:(quantize ~stream:2 (saved w)) in
  let dw =
    product ~lhs:(quantize ~stream:3 (transpose dy)) ~rhs:(quantize ~stream:4 (saved x))
  in
  ~value, ~dx, ~dw
;;
