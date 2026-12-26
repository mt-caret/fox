open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op

(* Stable bitonic sort for static axis lengths. The adapter has index_select but no
   variadic sort. Each pass compares disjoint pairs in parallel, preserving the original
   index to break ties. The circuit has O(log^2 n) passes. *)
let run builder value ~dims ~dim ~descending =
  let n = dims.:(dim) in
  let width = if n = 0 then 0 else Int.ceil_pow2 n in
  let padded = Iarray.set dims dim width in
  let expand vector = X.broadcast_in_dim_iarray vector ~dims:padded ~axes:[: dim :] in
  let positions =
    let iota = Tensor.Typed.I64.init ~dims:[: width :] ~f:(fun i -> I64.of_int i.:(0)) in
    X.constant builder (Tensor.Private.to_int64_bigarray iota)
  in
  let fill i =
    X.scalar_s64 builder (I64.of_int i)
    |> X.broadcast_in_dim_iarray ~dims:[: width :] ~axes:[::]
  in
  let before x i y j =
    let nan_x = X.ne x x in
    let nan_y = X.ne y y in
    let ordered =
      if descending
      then X.bit_or (X.gt x y) (X.bit_and nan_x (X.bit_not nan_y))
      else X.bit_or (X.lt x y) (X.bit_and nan_y (X.bit_not nan_x))
    in
    let tied = X.bit_or (X.eq x y) (X.bit_and nan_x nan_y) in
    let ordered = X.bit_or ordered (X.bit_and tied (X.lt i j)) in
    if n = width
    then ordered
    else (
      (* Padding always follows real entries, including infinities and NaNs. *)
      let past_end = expand (fill n) in
      let valid_i = X.lt i past_end in
      let valid_j = X.lt j past_end in
      X.select ~mask:(X.eq valid_i valid_j) ~on_true:ordered ~on_false:valid_i)
  in
  let stage (x, i) ~block ~stride =
    let low bit = X.eq (X.bit_and positions (fill bit)) (fill 0) in
    let prefer_first = expand (X.eq (low block) (low stride)) in
    let indices = X.bit_xor positions (fill stride) in
    let peer t = X.index_select t ~axis:dim ~indices in
    let y = peer x in
    let j = peer i in
    let mask = X.eq prefer_first (before x i y j) in
    X.select ~mask ~on_true:x ~on_false:y, X.select ~mask ~on_true:i ~on_false:j
  in
  let x =
    if n = width
    then value
    else X.index_select value ~axis:dim ~indices:(X.min positions (fill (n - 1)))
  in
  let state = ref (x, expand positions) in
  if width > 1
  then
    for k = 1 to Int.ceil_log2 width do
      for j = k - 1 downto 0 do
        state := stage !state ~block:(1 lsl k) ~stride:(1 lsl j)
      done
    done;
  let indices = snd !state in
  if n = width
  then indices
  else X.slice_iarray indices ~starts:(Iarray.map dims ~f:(fun _ -> 0)) ~limits:dims
;;
