open! Core
open! Ox
open! Fox_core

type t =
  { keep : Value.t [@shape [ batch; time ]]
  ; mass : Value.t [@shape [ batch; time ]]
  }
[@@deriving fox]

let limit = 16

(* At position [i], add the history ending at [i-2]. Its continuation is [i-1], the most
   recent one strictly before [i]. Entries in the same bucket are a linked list in
   descending time order. Verify every token even on a hash hit. *)
let iter_matches tokens ~f =
  let buckets = 1024 in
  let last = Array.create_local ~len:buckets (-1) in
  let width = Array.length tokens in
  let previous = Array.create_local ~len:width (-1) in
  let bucket i = tokens.(i) land (buckets - 1) in
  let start = ref 0 in
  for i = 0 to width - 2 do
    if tokens.(i) = 50_256 then start := i;
    if i - !start >= 2
    then (
      let k = bucket (i - 2) in
      previous.(i - 2) <- last.(k);
      last.(k) <- i - 2);
    let best = ref 0 in
    let count = ref 0 in
    let hits = ref 0 in
    let pos = ref last.(bucket i) in
    while !pos >= !start do
      let j = !pos in
      let n = ref 0 in
      while !n < limit && j - !n >= !start && tokens.(i - !n) = tokens.(j - !n) do
        Int.incr n
      done;
      if !n > !best
      then (
        best := !n;
        count := 0;
        hits := 0);
      if !n > 0 && !n = !best
      then (
        Int.incr count;
        if tokens.(j + 1) = tokens.(i + 1) then Int.incr hits);
      pos := previous.(j)
    done;
    f ~i ~length:!best ~count:!count ~hits:!hits
  done
;;

(* Fixed curve from modded-nanoGPT #461. *)
let weights =
  Iarray.init (limit + 1) ~f:(fun n ->
    let depth = Float.of_int n /. Float.of_int limit in
    0.5 *. depth *. depth *. Float.sqrt depth)
;;

let prepare windows =
  let batch, time =
    match Tensor.Typed.dims windows with
    | [: b; n :] when n > 1 -> b, n - 1
    | _ -> invalid_arg "Suffix.prepare: expected token windows"
  in
  let dims = [: batch; time :] in
  let keep = Tensor.Typed.F32.create ~dims #1.s in
  let mass = Tensor.Typed.F32.create ~dims #0.s in
  for row = 0 to batch - 1 do
    let tokens =
      Array.init (time + 1) ~f:(fun i ->
        Tensor.Typed.I64.get windows [: row; i :] |> I64.to_int_trunc)
    in
    iter_matches tokens ~f:(fun ~i ~length ~count ~hits ->
      if count > 0
      then (
        let a = weights.:(length) in
        let value = a *. Float.of_int hits /. Float.of_int count in
        Tensor.Typed.F32.set keep [: row; i :] (F32.unbox (Float32.of_float (1. -. a)));
        Tensor.Typed.F32.set mass [: row; i :] (F32.unbox (Float32.of_float value))))
  done;
  { keep = Value.of_typed_tensor keep; mass = Value.of_typed_tensor mass }
;;

let%fox mix ({ keep; mass } : t) (nll : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  (* With the decoder's bounded scores, exp(nll) fits in Float32. This form leaves
     positions without a matching history unchanged. *)
  let ratio = Value.add keep (Value.mul mass (Value.exp nll)) in
  Value.sub nll (Value.log ratio)
;;

let%expect_test "longest histories, tied continuations and document resets" =
  let show tokens =
    iter_matches tokens ~f:(fun ~i ~length ~count ~hits ->
      if count > 0
      then print_s [%message (i : int) (length : int) (count : int) (hits : int)])
  in
  show [| 7; 3; 7; 4; 7; 3; 7; 4 |];
  [%expect
    {|
    ((i 2) (length 1) (count 1) (hits 0))
    ((i 4) (length 1) (count 2) (hits 1))
    ((i 5) (length 2) (count 1) (hits 1))
    ((i 6) (length 3) (count 1) (hits 1))
    |}];
  show [| 7; 3; 50_256; 7; 3; 7; 9 |];
  [%expect {| ((i 5) (length 1) (count 1) (hits 0)) |}];
  show [| 7; 3; 1_031; 3 |];
  [%expect {| |}];
  show [| 7; 7; 7; 7 |];
  [%expect {| ((i 2) (length 1) (count 1) (hits 1)) |}]
;;

let%expect_test "the target chooses a histogram bin after matching the visible history" =
  let show ~target =
    let row = List.init 22 ~f:(fun i -> if i = 21 then target else 3L) in
    let window = Tensor.Typed.of_list2_exn Int64 [ row ] in
    let scores = prepare window in
    let nll =
      Tensor.Typed.F32.create
        ~dims:[: 1; 21 :]
        (F32.unbox (Float32.of_float (Float.log 4.)))
      |> Value.of_typed_tensor
    in
    let loss = Fox.jit ~result:`Host mix scores nll |> Value.to_tensor_exn in
    List.map [ 0; 20 ] ~f:(fun i ->
      Tensor.get_exn Float32 loss [: 0; i :]
      |> Float32.to_float
      |> Float.neg
      |> Float.exp
      |> Float.round_decimal ~decimal_digits:6)
    |> [%sexp_of: float list]
    |> print_s
  in
  show ~target:3L;
  [%expect {| (0.25 0.625) |}];
  show ~target:4L;
  [%expect {| (0.25 0.125) |}]
;;
