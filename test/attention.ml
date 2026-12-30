open! Base
open! Ox_kernel
open Stdlib.Bigarray
open Openxla

(* With Q = K = 0, the unmasked part of row [i] is constant, equal to 1 / (i + 1).
   Identity V and identity cotangent expose the actual dropout mask in the output and its
   transpose in dV. *)
let check client type_ =
  let module A = Op.Cudnn_attention in
  let n = 64 in
  let builder = Builder.create "causal_attention" in
  let shape = Shape.create_iarray BF16 [: 1; n; 1; n :] in
  let input = Op.parameter builder ~index:0 shape in
  let value = Op.convert input type_ in
  let seed = Op.parameter builder ~index:1 (Shape.create_iarray S64 [::]) in
  let zeros = Op.zeros_like value in
  let qkv =
    Op.concatenate_iarray [: zeros; zeros; value :] ~axis:2
    |> fun x -> Op.reshape_iarray x [: 1; n; 3; 1; n :]
  in
  let run ?dropout ?(cotangent = value) () =
    let t = A.forward ?dropout qkv in
    let dv =
      Op.slice_iarray
        (A.backward t ~cotangent)
        ~starts:[: 0; 0; 2; 0; 0 :]
        ~limits:[: 1; n; 3; 1; n :]
    in
    ~output:(Op.convert (A.output t) F32), ~dv:(Op.convert dv F32)
  in
  let ~output, ~dv = run () in
  (* Two gradients with identical shapes exercise both a miss and a hit in cuDNN's graph
     cache. Distinct cotangents keep both calls live. *)
  let ~output:_, ~dv:negative_dv = run ~cotangent:(Op.neg value) () in
  let rate = 0.2 in
  let ~output:masked, ~dv:masked_dv = run ~dropout:(~rate, ~seed) () in
  let computation =
    Computation.tuple_iarray [: output; dv; masked; masked_dv; negative_dv :]
  in
  let executable = Executable.compile client computation in
  let identity = Genarray.create int16_unsigned c_layout [| 1; n; 1; n |] in
  Genarray.fill identity 0;
  for i = 0 to n - 1 do
    Genarray.set identity [| 0; i; 0; i |] 0x3f80
  done;
  let execute key =
    let key = Genarray.init int64 c_layout [||] (fun _ -> key) in
    let results =
      Executable.run_map
        executable
        ~inputs:(fun scope -> exclave_
          let value = Buffer.of_bf16_bits_in scope client identity in
          let seed = Buffer.of_bigarray_in scope client key in
          [: value; seed :])
        ~f:(fun _ buffer -> reshape_2 (Buffer.to_bigarray buffer ~kind:float32) n n)
    in
    let output = Iarray.get results 0
    and dv = Iarray.get results 1
    and masked = Iarray.get results 2
    and masked_dv = Iarray.get results 3
    and negative_dv = Iarray.get results 4 in
    let close ~expected actual =
      if Float.(not (abs (actual - expected) <= 0.005 * expected))
      then raise_s [%message (expected : float) (actual : float)]
    in
    List.init n ~f:(fun i ->
      List.init n ~f:(fun j ->
        let p = if j > i then 0. else 1. /. Float.of_int (i + 1) in
        close ~expected:p output.{i, j};
        close ~expected:p dv.{j, i};
        close ~expected:p (-.negative_dv.{j, i});
        let dropped = Float.(masked.{i, j} = 0.) in
        let p = if dropped then 0. else p /. (1. -. rate) in
        close ~expected:p masked.{i, j};
        close ~expected:p masked_dv.{j, i};
        dropped))
  in
  (* Changing only the high 32 bits must still change the mask. *)
  let first = execute 13L in
  if [%equal: bool list list] first (execute Int64.(13L + shift_left 1L 40))
  then failwith "Distinct attention keys produced the same dropout mask";
  if not ([%equal: bool list list] first (execute 13L))
  then failwith "A repeated attention key changed the dropout mask";
  (* Check the nanoGPT rate across many keys. Masked entries above the diagonal have zero
     weight unconditionally, so count only the causal triangle. *)
  let samples = 128 in
  let kept =
    List.init samples ~f:(fun i -> execute (Int64.of_int i))
    |> List.sum (module Int) ~f:(fun mask ->
      List.sum (module Int) mask ~f:(List.count ~f:not))
  in
  let total = samples * n * (n + 1) / 2 in
  let observed = 1. -. (Float.of_int kept /. Float.of_int total) in
  if Float.(abs (observed - rate) > 0.01)
  then raise_s [%message "Unexpected dropout frequency" (rate : float) (observed : float)]
;;

let run client = List.iter [ Element_type.BF16; F16 ] ~f:(check client)
