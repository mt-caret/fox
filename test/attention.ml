open! Base
open! Ox_kernel
open Stdlib.Bigarray
open Openxla

(* With Q = K = 0, row [i] assigns [1 / min window (i + 1)] to each visible key. Identity
   V and identity cotangent expose the actual dropout mask in the output and its transpose
   in dV. *)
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
  let run ?window ?dropout ?(cotangent = value) () =
    let t = A.forward ?window ?dropout qkv in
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

let probability ~window ~row ~column =
  if column > row || column <= row - window
  then 0.
  else 1. /. Float.of_int (Int.min window (row + 1))
;;

let check_dense client type_ =
  let ~builder:_, ~value, ~run = build type_ in
  let ~output, ~dv = run () in
  (* A window wider than the sequence shares the unrestricted graph. Distinct cotangents
     keep both backward calls live, exercising a miss and a hit in cuDNN's graph cache. *)
  let ~output:_, ~dv:negative_dv =
    run ~window:Int.max_value ~cotangent:(Op.neg value) ()
  in
  (* Keep three different windows live on the same graph. For a 19-key window, query 19
     must still see column 1 but must no longer see column 0. *)
  let ~output:band, ~dv:band_dv = run ~window:19 () in
  let ~output:one, ~dv:one_dv = run ~window:1 () in
  let executable =
    Computation.tuple_iarray [: output; dv; negative_dv; band; band_dv; one; one_dv :]
    |> Executable.compile client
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
      let p = probability ~window:n ~row:i ~column:j in
      close ~expected:p output.{i, j};
      close ~expected:p dv.{j, i};
      close ~expected:p (-.negative_dv.{j, i});
      let check ~window ~output ~dv =
        let p = probability ~window ~row:i ~column:j in
        close ~expected:p results.:(output).{i, j};
        close ~expected:p results.:(dv).{j, i}
      in
      check ~window:19 ~output:3 ~dv:4;
      check ~window:1 ~output:5 ~dv:6
    done
  done
;;

let check_dropout client type_ ~window =
  let ~builder, ~value:_, ~run = build type_ in
  let seed = Op.parameter builder ~index:1 (Shape.create_iarray S64 [::]) in
  let rate = 0.2 in
  let ~output, ~dv = run ~window ~dropout:(~rate, ~seed) () in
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
        let p = probability ~window ~row:i ~column:j in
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
  (* Estimate the dropout rate over just the keys inside the causal window. *)
  let samples = 128 in
  let kept =
    List.init samples ~f:(fun i -> execute (Int64.of_int i))
    |> List.sum (module Int) ~f:(fun mask ->
      List.sum (module Int) mask ~f:(List.count ~f:not))
  in
  let total = samples * ((n * window) - (window * (window - 1) / 2)) in
  let observed = 1. -. (Float.of_int kept /. Float.of_int total) in
  if Float.(abs (observed - rate) > 0.01)
  then raise_s [%message "Unexpected dropout frequency" (rate : float) (observed : float)]
;;

(* One nonzero channel makes every entry of dQ, dK and dV cheap to compute on the host.
   Nonconstant scores and an odd window exercise both boundaries independently of the
   identity-matrix test above. *)
let check_window_gradient client type_ ~window =
  let module A = Op.Cudnn_attention in
  let time = 192
  and depth = 64 in
  let q i = Float.of_int ((i % 7) - 3) /. 2. in
  let k j = Float.of_int ((3 * j % 11) - 5) /. 4. in
  let v j = Float.of_int ((5 * j % 13) - 6) /. 4. in
  let dy i = Float.of_int ((7 * i % 9) - 4) /. 4. in
  let packed = [: 1; time; 3; 1; depth :] in
  let dims = [: 1; time; 1; depth :] in
  let builder = Builder.create "sliding_window_gradient" in
  let parameter ~index dims =
    Op.parameter builder ~index (Shape.create_iarray F32 dims)
    |> fun x -> Op.convert x type_
  in
  let t = A.forward ~window (parameter ~index:0 packed) in
  let grad = A.backward t ~cotangent:(parameter ~index:1 dims) in
  let executable =
    Computation.tuple_iarray [: Op.convert (A.output t) F32; Op.convert grad F32 :]
    |> Executable.compile client
  in
  let input =
    Genarray.init float32 c_layout (Iarray.to_array packed) (fun p ->
      if p.(4) = 0 then [| q; k; v |].(p.(2)) p.(1) else 0.)
  in
  let cotangent =
    Genarray.init float32 c_layout (Iarray.to_array dims) (fun p ->
      if p.(3) = 0 then dy p.(1) else 0.)
  in
  let results =
    Executable.run_map
      executable
      ~inputs:(fun scope -> exclave_
        let x = Buffer.of_bigarray_in scope client input in
        let g = Buffer.of_bigarray_in scope client cotangent in
        [: x; g :])
      ~f:(fun index b ->
        let rows = if index = 0 then time else 3 * time in
        reshape_2 (Buffer.to_bigarray b ~kind:float32) rows depth)
  in
  let y = Array.create ~len:time 0. in
  let dq = Array.copy y
  and dk = Array.copy y
  and dv = Array.copy y in
  let scale = 1. /. Float.sqrt (Float.of_int depth) in
  for i = 0 to time - 1 do
    let start = Int.max 0 (i - window + 1) in
    let score j = Float.exp (q i *. k j *. scale) in
    let denom = ref 0. in
    for j = start to i do
      denom := !denom +. score j
    done;
    let p j = score j /. !denom in
    for j = start to i do
      y.(i) <- y.(i) +. (p j *. v j)
    done;
    for j = start to i do
      let ds = p j *. dy i *. (v j -. y.(i)) *. scale in
      dq.(i) <- dq.(i) +. (ds *. k j);
      dk.(j) <- dk.(j) +. (ds *. q i);
      dv.(j) <- dv.(j) +. (p j *. dy i)
    done
  done;
  let check ~tensor ~row ~expected values =
    for col = 0 to depth - 1 do
      let expected = if col = 0 then expected else 0. in
      let tolerance =
        if window = 1 || col <> 0 then 0. else 0.002 +. (0.01 *. Float.abs expected)
      in
      let actual = values.{row, col} in
      if not Float.(abs (actual - expected) <= tolerance)
      then
        raise_s
          [%message
            "Windowed attention"
              (tensor : string)
              (row : int)
              (col : int)
              (window : int)
              (expected : float)
              (actual : float)]
    done
  in
  for i = 0 to time - 1 do
    check ~tensor:"y" ~row:i ~expected:y.(i) results.:(0);
    check ~tensor:"dQ" ~row:(3 * i) ~expected:dq.(i) results.:(1);
    check ~tensor:"dK" ~row:((3 * i) + 1) ~expected:dk.(i) results.:(1);
    check ~tensor:"dV" ~row:((3 * i) + 2) ~expected:dv.(i) results.:(1)
  done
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
    check_window_gradient client type_ ~window:1;
    check_window_gradient client type_ ~window:37;
    check_overwrite client type_;
    (* The pinned cuDNN frontend rejects deterministic backward with dropout on SM10. *)
    match dropout with
    | true ->
      check_dropout client type_ ~window:n;
      check_dropout client type_ ~window:19
    | false -> ())
;;
