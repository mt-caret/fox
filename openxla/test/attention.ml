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

(* A scalar reference checks grouping and gradient accumulation independently of the
   packing and strides used by either cuDNN graph. Vary the batch, head and time and
   activate opposite ends of the query/key and value depth axes. *)
let check_separate ?(packed = false) ?(backward = true) client type_ ~kv_heads ~window =
  let module A = Op.Cudnn_attention.Separate in
  let batch = 2
  and time = 13
  and heads = 6
  and depth = 64 in
  let group = heads / kv_heads in
  let builder = Builder.create "separate_attention" in
  let data ~index ~heads ~coordinate ~f =
    let dims = [: batch; time; heads; depth :] in
    let op = Op.parameter builder ~index (Shape.create_iarray F32 dims) in
    let host =
      Genarray.init float32 c_layout (Iarray.to_array dims) (fun i ->
        if i.(3) = coordinate then f ~batch:i.(0) ~head:i.(2) i.(1) else 0.)
    in
    ~op:(Op.convert op type_), ~host
  in
  let q ~batch ~head i = Float.of_int ((((3 * i) + head + (5 * batch)) % 13) - 6) /. 4. in
  let k ~batch ~head i = Float.of_int ((((5 * i) + (2 * head) + batch) % 11) - 5) /. 2. in
  let v ~batch ~head i = Float.of_int ((((4 * i) + (3 * head) + batch) % 9) - 4) /. 4. in
  let dy ~batch ~head i =
    Float.of_int ((((7 * i) + (5 * head) + batch) % 13) - 6) /. 4.
  in
  let ~op:query, ~host:hq = data ~index:0 ~heads ~coordinate:0 ~f:q in
  let ~op:key, ~host:hk = data ~index:1 ~heads:kv_heads ~coordinate:0 ~f:k in
  let ~op:value, ~host:hv = data ~index:2 ~heads:kv_heads ~coordinate:(depth - 1) ~f:v in
  let ~op:cotangent, ~host:hdy = data ~index:3 ~heads ~coordinate:(depth - 1) ~f:dy in
  let is_start b i =
    match b, i with
    | 0, (1 | 4 | 5 | 7 | 11) | 1, (0 | 2) -> true
    | _ -> false
  in
  let segments =
    match packed with
    | false -> None
    | true ->
      let starts =
        Op.parameter builder ~index:4 (Shape.create_iarray Pred [: batch; time :])
      in
      Some (Op.Cudnn_attention.Segments.create ~slots_per_row:5 starts)
  in
  let t = A.forward ?segments ?window ~query ~key ~value () in
  let roots =
    match backward with
    | false -> [: A.output t :]
    | true ->
      let ~query:dq, ~key:dk, ~value:dv = A.backward t ~cotangent in
      (* Different cotangents keep two backward calls with the same graph fingerprint
         live. Under deterministic execution the second call must reuse the first graph. *)
      let ~query:_, ~key:_, ~value:negative_dv =
        A.backward t ~cotangent:(Op.neg cotangent)
      in
      [: A.output t; dq; dk; dv; negative_dv :]
  in
  let executable =
    Iarray.map roots ~f:(fun op -> Op.convert op F32)
    |> Computation.tuple_iarray
    |> Executable.compile client
  in
  let run ~starts ~perturb =
    let mask =
      Genarray.init char c_layout [| batch; time |] (fun i ->
        if starts i.(0) i.(1) then '\001' else '\000')
    in
    let changed data =
      match perturb with
      | None -> data
      | Some change ->
        Genarray.init float32 c_layout (Genarray.dims data) (fun i ->
          if i.(0) = 0 && change i.(1) then 0.25 else Genarray.get data i)
    in
    let q = changed hq
    and k = changed hk
    and v = changed hv
    and dy = changed hdy in
    Executable.run_map
      executable
      ~inputs:(fun scope -> exclave_
        let upload x = exclave_ Buffer.of_bigarray_in scope client x in
        match packed with
        | false -> [: upload q; upload k; upload v; upload dy :]
        | true -> [: upload q; upload k; upload v; upload dy; upload mask :])
      ~f:(fun _ buffer -> Buffer.to_bigarray buffer ~kind:float32)
  in
  let results = run ~starts:is_start ~perturb:None in
  let window = Option.value window ~default:time in
  let scale = 1. /. Float.sqrt (Float.of_int depth) in
  for b = 0 to batch - 1 do
    let check index ~coordinate ~head i expected =
      let actual = Genarray.get results.:(index) [| b; i; head; coordinate |] in
      if not Float.(abs (expected - actual) <= 0.008 + (0.012 * abs expected))
      then
        raise_s
          [%message
            "Incorrect separate attention result"
              (kv_heads : int)
              (window : int)
              (index : int)
              (b : int)
              (head : int)
              (i : int)
              (expected : float)
              (actual : float)]
    in
    for shared = 0 to kv_heads - 1 do
      let k = k ~batch:b ~head:shared in
      let v = v ~batch:b ~head:shared in
      let dk = Array.create ~len:time 0. in
      let dv = Array.create ~len:time 0. in
      for head = shared * group to ((shared + 1) * group) - 1 do
        let q = q ~batch:b ~head in
        let dy = dy ~batch:b ~head in
        for i = 0 to time - 1 do
          let rec start j =
            if j = 0 || j = i - window + 1 || (packed && is_start b j)
            then j
            else start (j - 1)
          in
          let start = start i in
          let score j = Float.exp (q i *. k j *. scale) in
          let sum f =
            let acc = ref 0. in
            for j = start to i do
              acc := !acc +. f j
            done;
            !acc
          in
          let total = sum score in
          let p j = score j /. total in
          let output = sum (fun j -> p j *. v j) in
          let ds j = dy i *. p j *. (v j -. output) *. scale in
          check 0 ~coordinate:(depth - 1) ~head i output;
          if backward then check 1 ~coordinate:0 ~head i (sum (fun j -> ds j *. k j));
          for j = start to i do
            dk.(j) <- dk.(j) +. (ds j *. q i);
            dv.(j) <- dv.(j) +. (p j *. dy i)
          done
        done
      done;
      if backward
      then (
        Array.iteri dk ~f:(check 2 ~coordinate:0 ~head:shared);
        Array.iteri dv ~f:(fun i expected ->
          check 3 ~coordinate:(depth - 1) ~head:shared i expected;
          check 4 ~coordinate:(depth - 1) ~head:shared i (-.expected)))
    done
  done;
  if packed
  then (
    (* Changing the suffix can leak through the key and value gradients even if the causal
       forward pass appears correct. Perturb both sides independently. *)
    let left = run ~starts:is_start ~perturb:(Some (fun i -> i < 5)) in
    let right = run ~starts:is_start ~perturb:(Some (fun i -> i >= 5)) in
    let overflow = run ~starts:(fun _ _ -> true) ~perturb:None in
    Iarray.iteri results ~f:(fun index result ->
      let width = (Genarray.dims result).(2) in
      for b = 0 to batch - 1 do
        for i = 0 to time - 1 do
          for head = 0 to width - 1 do
            for d = 0 to depth - 1 do
              let pos = [| b; i; head; d |] in
              if not (Float.equal (Genarray.get overflow.:(index) pos) 0.)
              then
                raise_s
                  [%message
                    "Nonzero result after overflow" (index : int) (pos : int array)];
              let check changed =
                if not
                     Float.(
                       abs (Genarray.get changed.:(index) pos -. Genarray.get result pos)
                       <= 0.001)
                then
                  raise_s
                    [%message "Cross-document dependency" (index : int) (pos : int array)]
              in
              if b > 0 || i >= 5 then check left;
              if b > 0 || i < 5 then check right
            done
          done
        done
      done))
;;

let run client ~deterministic =
  (* cuDNN rejects deterministic backward with ragged offsets on SM8x and SM12x. Always
     exercise the forward graph and boundary checks. *)
  let backward =
    match Client.cuda_capability client with
    | Some { major = 8 | 12; minor = _ } -> not deterministic
    | _ -> true
  in
  List.iter [ Element_type.BF16; F16 ] ~f:(fun type_ ->
    check_dense client type_;
    check_separate client type_ ~kv_heads:6 ~window:None;
    check_separate client type_ ~kv_heads:2 ~window:(Some 5);
    check_separate client type_ ~kv_heads:1 ~window:None;
    check_separate ~packed:true ~backward client type_ ~kv_heads:6 ~window:None;
    check_separate ~packed:true ~backward client type_ ~kv_heads:2 ~window:(Some 5);
    check_separate ~packed:true ~backward client type_ ~kv_heads:1 ~window:None;
    check_window_gradient client type_ ~window:1;
    check_window_gradient client type_ ~window:37;
    check_overwrite client type_;
    (* The pinned cuDNN frontend rejects deterministic backward with dropout on SM10. *)
    match deterministic with
    | true -> ()
    | false ->
      check_dropout client type_ ~window:n;
      check_dropout client type_ ~window:19)
;;
