open! Base
open! Ox_kernel
open Stdlib.Bigarray
open Openxla

(* With Q = K = 0, the unmasked part of row [i] is constant, equal to 1 / (i + 1).
   Identity V and identity cotangent expose the actual dropout mask in the output and its
   transpose in dV. *)
let n = 64

let build type_ =
  let module A = Op.Cudnn_attention in
  let builder = Builder.create "causal_attention" in
  let shape = Shape.create_iarray BF16 [: 1; n; 1; n :] in
  let input = Op.parameter builder ~index:0 shape in
  let value = Op.convert input type_ in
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
  ~builder, ~value, ~run
;;

let identity () =
  let identity = Genarray.create int16_unsigned c_layout [| 1; n; 1; n |] in
  Genarray.fill identity 0;
  for i = 0 to n - 1 do
    Genarray.set identity [| 0; i; 0; i |] 0x3f80
  done;
  identity
;;

let download _ buffer = reshape_2 (Buffer.to_bigarray buffer ~kind:float32) n n

let close ~expected actual =
  if Float.(not (abs (actual - expected) <= 0.005 * expected))
  then raise_s [%message (expected : float) (actual : float)]
;;

let probability ~row ~column = if column > row then 0. else 1. /. Float.of_int (row + 1)

let check_dense client type_ =
  let ~builder:_, ~value, ~run = build type_ in
  let ~output, ~dv = run () in
  (* Two gradients with identical shapes exercise both a miss and a hit in cuDNN's graph
     cache. Distinct cotangents keep both calls live. *)
  let ~output:_, ~dv:negative_dv = run ~cotangent:(Op.neg value) () in
  let executable =
    Computation.tuple_iarray [: output; dv; negative_dv :] |> Executable.compile client
  in
  let results =
    Executable.run_map
      executable
      ~inputs:(fun scope -> exclave_
        [: Buffer.of_bf16_bits_in scope client (identity ()) :])
      ~f:download
  in
  let output = Iarray.get results 0
  and dv = Iarray.get results 1
  and negative_dv = Iarray.get results 2 in
  for i = 0 to n - 1 do
    for j = 0 to n - 1 do
      let p = probability ~row:i ~column:j in
      close ~expected:p output.{i, j};
      close ~expected:p dv.{j, i};
      close ~expected:p (-.negative_dv.{j, i})
    done
  done
;;

let check_dropout client type_ =
  let ~builder, ~value:_, ~run = build type_ in
  let seed = Op.parameter builder ~index:1 (Shape.create_iarray S64 [::]) in
  let rate = 0.2 in
  let ~output, ~dv = run ~dropout:(~rate, ~seed) () in
  let executable =
    Computation.tuple_iarray [: output; dv :] |> Executable.compile client
  in
  let identity = identity () in
  let execute key =
    let key = Genarray.init int64 c_layout [||] (fun _ -> key) in
    let results =
      Executable.run_map
        executable
        ~inputs:(fun scope -> exclave_
          let value = Buffer.of_bf16_bits_in scope client identity in
          let seed = Buffer.of_bigarray_in scope client key in
          [: value; seed :])
        ~f:download
    in
    let masked = Iarray.get results 0
    and masked_dv = Iarray.get results 1 in
    List.init n ~f:(fun i ->
      List.init n ~f:(fun j ->
        let p = probability ~row:i ~column:j in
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

(* Alternate dense inputs and zeros on the same executable. The entire output and packed
   dQKV must be overwritten, including when cuDNN reuses its workspace. *)
let check_overwrite client type_ =
  let module A = Op.Cudnn_attention in
  let dims = [: 1; 128; 3; 2; 64 :] in
  let builder = Builder.create "overwrite_packed_attention" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray BF16 dims) in
  let t = A.forward (Op.convert input type_) in
  let y = A.output t in
  let dqkv = A.backward t ~cotangent:y in
  let executable =
    Computation.tuple_iarray [: Op.convert y BF16; Op.convert dqkv BF16 :]
    |> Executable.compile client
  in
  let run ~zero =
    let bits =
      Genarray.init int16_unsigned c_layout (Iarray.to_array dims) (fun i ->
        if zero then 0 else if (i.(1) + i.(2) + i.(4)) % 3 = 0 then 0x3f80 else 0xbf00)
    in
    Executable.run_map
      executable
      ~inputs:(fun scope -> exclave_ [: Buffer.of_bf16_bits_in scope client bits :])
      ~f:(fun output b ->
        let tensor = Buffer.to_bf16_bits b in
        let flat =
          reshape_1 tensor (Array.fold (Genarray.dims tensor) ~init:1 ~f:( * ))
        in
        let nonzero = ref false in
        for i = 0 to Array1.dim flat - 1 do
          let x = flat.{i} land 0x7fff in
          if x >= 0x7f80
          then raise_s [%message "Nonfinite packed attention" (output : int) (i : int)];
          if x <> 0 then nonzero := true
        done;
        if Bool.equal !nonzero zero
        then
          raise_s
            [%message "Unexpected packed attention output" (output : int) (zero : bool)])
    |> ignore
  in
  run ~zero:false;
  run ~zero:true;
  run ~zero:false
;;

let run client ~dropout =
  List.iter [ Element_type.BF16; F16 ] ~f:(fun type_ ->
    check_dense client type_;
    check_overwrite client type_;
    (* The pinned cuDNN frontend rejects deterministic backward with dropout on SM10. *)
    match dropout with
    | true -> check_dropout client type_
    | false -> ())
;;
