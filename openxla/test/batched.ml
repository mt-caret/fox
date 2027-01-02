open! Base
open Stdlib.Bigarray
open Openxla

let run client =
  let builder = Builder.create "batched_matmul" in
  let param index dims = Op.parameter builder ~index (Shape.create F32 dims) in
  let left = param 0 [| 2; 2; 3 |]
  and right = param 1 [| 2; 3; 2 |] in
  let v = param 2 [| 3 |] in
  let paired = Op.matmul left right in
  (* [2;1] and [2] broadcast to [2;2], giving all four pairs of matrices. *)
  let pairs = Op.matmul (Op.reshape left [| 2; 1; 2; 3 |]) right in
  let outputs =
    Computation.tuple
      [| paired
       ; pairs
       ; Op.matmul left v
       ; Op.matmul v right
       ; Op.matmul left (Op.reshape v [| 3; 1 |])
       ; Op.matmul v v
      |]
  in
  let input dims values =
    Array1.of_array float32 c_layout values
    |> genarray_of_array1
    |> fun data -> Buffer.of_bigarray client (reshape data dims)
  in
  let results =
    Executable.run
      (Executable.compile client outputs)
      [| input [| 2; 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6.; 2.; 0.; 1.; -1.; 1.; 0. |]
       ; input [| 2; 3; 2 |] [| 1.; 0.; 0.; 1.; 1.; -1.; 2.; 1.; 0.; -1.; 1.; 2. |]
       ; input [| 3 |] [| 1.; -1.; 2. |]
      |]
  in
  let check i dims expected =
    let actual = Buffer.to_bigarray results.(i) ~kind:float32 in
    [%test_eq: int array] (Genarray.dims actual) dims;
    let flat = reshape_1 actual (Array.length expected) in
    Array.iteri expected ~f:(fun j x -> assert (Float.(flat.{j} = x)))
  in
  check 0 [| 2; 2; 2 |] [| 4.; -1.; 10.; -1.; 5.; 4.; -2.; -2. |];
  check
    1
    [| 2; 2; 2; 2 |]
    [| 4.; -1.; 10.; -1.; 5.; 5.; 14.; 11.; 3.; -1.; -1.; 1.; 5.; 4.; -2.; -2. |];
  check 2 [| 2; 2 |] [| 5.; 11.; 4.; -2. |];
  check 3 [| 2; 2 |] [| 3.; -3.; 4.; 6. |];
  check 4 [| 2; 2; 1 |] [| 5.; 11.; 4.; -2. |];
  check 5 [||] [| 6. |];
  let shape a b =
    let builder = Builder.create "matmul_shape" in
    let x = Op.parameter builder ~index:0 (Shape.create F32 a) in
    let y = Op.parameter builder ~index:1 (Shape.create F32 b) in
    Op.matmul x y |> Op.shape |> Shape.dims
  in
  [%test_eq: int array] (shape [| 0; 2; 3 |] [| 1; 3; 4 |]) [| 0; 2; 4 |];
  [%test_eq: int array] (shape [| 0; 2; 3 |] [| 3; 4 |]) [| 0; 2; 4 |];
  [%test_eq: int array] (shape [| 2; 3; 4; 5 |] [| 5; 7 |]) [| 2; 3; 4; 7 |];
  (* Shared-RHS matmul lowers directly to DotGeneral without broadcasting rhs. *)
  let check_shared_rhs ~lhs_dims ~rhs_dims ~expected_contracting =
    let b = Builder.create "shared_rhs_hlo" in
    let x = Op.parameter b ~index:0 (Shape.create_iarray F32 lhs_dims) in
    let w = Op.parameter b ~index:1 (Shape.create_iarray F32 rhs_dims) in
    let hlo = Computation.build (Op.matmul x w) |> Computation.to_hlo_text in
    assert (not (String.is_substring hlo ~substring:"broadcast("));
    assert (not (String.is_substring hlo ~substring:"lhs_batch_dims="));
    assert (String.is_substring hlo ~substring:expected_contracting)
  in
  check_shared_rhs
    ~lhs_dims:[: 2; 64; 384 :]
    ~rhs_dims:[: 384; 128 :]
    ~expected_contracting:"lhs_contracting_dims={2}, rhs_contracting_dims={0}";
  check_shared_rhs
    ~lhs_dims:[: 2; 64; 384 :]
    ~rhs_dims:[: 384 :]
    ~expected_contracting:"lhs_contracting_dims={2}, rhs_contracting_dims={0}";
  check_shared_rhs
    ~lhs_dims:[: 2; 3; 4; 5 :]
    ~rhs_dims:[: 5; 7 :]
    ~expected_contracting:"lhs_contracting_dims={3}, rhs_contracting_dims={0}";
  let invalid a b =
    match shape a b with
    | exception Invalid_argument _ -> ()
    | _ -> failwith "matmul accepted incompatible dimensions"
  in
  invalid [||] [| 2; 3; 4 |];
  invalid [| 2; 2; 3 |] [| 4; 3; 2 |];
  invalid [| 2; 2; 3 |] [| 2; 1; 2 |]
;;

let check_hlo computation ~precision =
  let hlo = Computation.to_hlo_text computation in
  let dots =
    String.split_lines hlo |> List.filter ~f:(String.is_substring ~substring:" dot(")
  in
  assert (not (List.is_empty dots));
  List.iter dots ~f:(fun line ->
    let matches =
      match precision with
      | `Default -> not (String.is_substring line ~substring:"operand_precision=")
      | `High -> String.is_substring line ~substring:"operand_precision={high,high}"
      | `Highest ->
        String.is_substring line ~substring:"operand_precision={highest,highest}"
    in
    if not matches then failwith [%string "Unexpected dot precision in %{line}"])
;;

let precision client =
  List.iter [ `Default; `High; `Highest ] ~f:(fun precision ->
    let b = Builder.create "dot_precision" in
    let v = Op.parameter b ~index:0 (Shape.create_iarray F32 [: 4 :]) in
    let m = Op.parameter b ~index:1 (Shape.create_iarray F32 [: 3; 2; 4 :]) in
    let products =
      Computation.tuple_iarray
        [: Op.dot ~precision v v; Op.matmul ~precision v v; Op.matmul ~precision m v :]
    in
    check_hlo products ~precision);
  let b = Builder.create "highest_precision" in
  let x = Op.parameter b ~index:0 (Shape.create_iarray F32 [: 2; 64; 384 :]) in
  let w = Op.parameter b ~index:1 (Shape.create_iarray F32 [: 384; 128 :]) in
  let product = Computation.build (Op.matmul ~precision:`Highest x w) in
  let executable = Executable.compile client product in
  (* The sum of 384 copies of 1 + 2^-12 is exact in F32. Rounding the inputs to TF32 first
     would give 384. *)
  Buffer.with_scope (fun scope ->
    let input dims value =
      let array = Genarray.create float32 c_layout dims in
      Genarray.fill array value;
      array
    in
    let left =
      Buffer.of_bigarray_in scope client (input [| 2; 64; 384 |] 1.000244140625)
    in
    let right = Buffer.of_bigarray_in scope client (input [| 384; 128 |] 1.) in
    let results = Executable.run_in scope executable (stack_ [: left; right :]) in
    let values = Buffer.to_bigarray results.:(0) ~kind:float32 in
    [%test_eq: float] (Genarray.get values [| 1; 63; 127 |]) 384.09375)
;;

let bf16 client =
  let builder = Builder.create "matmul_f32" in
  let vector = Op.parameter builder ~index:0 (Shape.create_iarray BF16 [: 2 :]) in
  let matrices = Op.broadcast_in_dim_iarray vector ~dims:[: 2; 1; 2 :] ~axes:[: 2 :] in
  let outputs =
    Computation.tuple_iarray
      [: Op.matmul_f32 ~precision:`Highest vector vector
       ; Op.matmul_f32 ~precision:`Highest matrices vector
      :]
  in
  check_hlo outputs ~precision:`Highest;
  let executable = Executable.compile client outputs in
  (* 16 * 16 + 1 = 257, halfway between two adjacent BF16 values. *)
  let bits = Array1.of_array int16_unsigned c_layout [| 0x4180; 0x3f80 |] in
  let arg = Buffer.of_bf16_bits client (genarray_of_array1 bits) in
  let result = Executable.run executable [| arg |] in
  let scalar = Buffer.to_bigarray result.(0) ~kind:float32 in
  [%test_eq: float] (Genarray.get scalar [||]) 257.;
  let matrix = Buffer.to_bigarray result.(1) ~kind:float32 in
  [%test_eq: int array] (Genarray.dims matrix) [| 2; 1 |];
  [%test_eq: float] (Genarray.get matrix [| 0; 0 |]) 257.;
  [%test_eq: float] (Genarray.get matrix [| 1; 0 |]) 257.;
  let b = Builder.create "reject_mixed_matmul" in
  let lhs = Op.parameter b ~index:0 (Shape.create_iarray F32 [: 2 :]) in
  let rhs = Op.parameter b ~index:1 (Shape.create_iarray BF16 [: 2 :]) in
  match Op.matmul_f32 lhs rhs with
  | exception Error _ -> ()
  | _ -> failwith "matmul_f32 accepted mixed operands"
;;
