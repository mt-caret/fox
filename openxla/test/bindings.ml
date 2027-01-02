open! Base
open Stdlib.Bigarray
open Openxla

let expect_error f =
  match f () with
  | () -> failwith "Expected Openxla.Error or Invalid_argument"
  | exception (Error _ | Invalid_argument _) -> ()
;;

let f32 values = genarray_of_array1 (Array1.of_array float32 c_layout values)
let f64 values = genarray_of_array1 (Array1.of_array float64 c_layout values)
let host32 buffer = array1_of_genarray (Buffer.to_bigarray buffer ~kind:float32)

let close actual expected =
  if Float.(is_nan actual || abs (actual -. expected) > 1e-5 *. max 1. (abs expected))
  then failwith [%string "Expected %{expected#Float}, got %{actual#Float}"]
;;

let check32 buffer expected =
  let actual = host32 buffer in
  assert (Array1.dim actual = Array.length expected);
  Array.iteri expected ~f:(fun i value -> close actual.{i} value)
;;

let tuple_barrier client =
  let builder = Builder.create "tuple_barrier" in
  let x = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 2 :]) in
  let y = Op.scalar_s32 builder #7l in
  let foreign = Op.scalar_s32 (Builder.create "other") #1l in
  assert (Iarray.is_empty (Op.optimization_barrier_many [::]));
  expect_error (fun () ->
    ignore (Op.optimization_barrier_many (stack_ [: x; y; foreign :])));
  let outputs = Op.optimization_barrier_many (stack_ [: x; y; Op.neg x :]) in
  let program = Computation.tuple_iarray outputs in
  let hlo = Computation.to_hlo_text program in
  let count substring =
    List.count (String.split_lines hlo) ~f:(String.is_substring ~substring)
  in
  [%test_eq: int] (count " opt-barrier(") 1;
  [%test_eq: int] (count " get-tuple-element(") 3;
  expect_error (fun () -> ignore (Op.optimization_barrier_many [: x; y :]));
  let executable = Executable.compile client program in
  let input = Buffer.of_bigarray client (f32 [| 1.; -2. |]) in
  let result = Executable.run executable [| input |] in
  check32 result.(0) [| 1.; -2. |];
  [%test_eq: int32] (Genarray.get (Buffer.to_bigarray result.(1) ~kind:int32) [||]) 7l;
  check32 result.(2) [| -1.; 2. |]
;;

(* Exercise escaping of quotes, backslashes and line breaks in XLA's config. *)
let triton_ir =
  {|
module {
  tt.func public @pair(%x: !tt.ptr<f32>, %sum: !tt.ptr<f32>, %square: !tt.ptr<f32>) {
    // Each program writes "sum" and "square" at the same index. \
    %i = tt.get_program_id x : i32
    %p = tt.addptr %x, %i : !tt.ptr<f32>, i32
    %q = tt.addptr %sum, %i : !tt.ptr<f32>, i32
    %r = tt.addptr %square, %i : !tt.ptr<f32>, i32
    %a = tt.load %p : !tt.ptr<f32>
    %b = arith.addf %a, %a : f32
    %c = arith.mulf %a, %a : f32
    tt.store %q, %b : !tt.ptr<f32>
    tt.store %r, %c : !tt.ptr<f32>
    tt.return
  }
}
|}
;;

let triton_program ?(aliases @ local = [::]) () =
  let shape = Shape.create_iarray F32 [: 3 :] in
  let x = Op.parameter (Builder.create "triton") ~index:0 shape in
  let call
    ?(aliases @ local = [::])
    ?(grid_x = 3)
    ?(num_warps = 1)
    ?(ir = triton_ir)
    (inputs @ local)
    =
    Op.unsafe_triton_call
      ~aliases
      ~name:"pair"
      ~ir
      ~grid:(~x:grid_x, ~y:1, ~z:1)
      ~num_warps
      ~num_stages:1
      ~results:[: shape; shape :]
      inputs [@nontail]
  in
  expect_error (fun () -> ignore (call ~grid_x:0 [: x :]));
  expect_error (fun () -> ignore (call ~num_warps:3 [: x :]));
  expect_error (fun () -> ignore (call ~ir:"a\000b" [: x :]));
  expect_error (fun () -> ignore (call [::]));
  let other = Op.parameter (Builder.create "other") ~index:0 shape in
  expect_error (fun () -> ignore (call [: x; other :]));
  let results = call ~aliases (stack_ [: x :]) in
  (* A live input must keep its original contents even when the kernel overwrites its
     private copy. Each program loads its own element before either store. *)
  Computation.tuple_iarray [: results.:(0); results.:(1); x :]
;;

let triton_run client =
  let input = Buffer.of_bigarray client (f32 [| -1.; 2.; 3. |]) in
  let run (aliases @ local) =
    let executable = Executable.compile client (triton_program ~aliases ()) in
    let result = Executable.run executable [| input |] in
    check32 result.(0) [| -2.; 4.; 6. |];
    check32 result.(1) [| 1.; 4.; 9. |];
    check32 result.(2) [| -1.; 2.; 3. |];
    check32 input [| -1.; 2.; 3. |]
  in
  run [::];
  run (stack_ [: { Op.parameter = 0; output = 1 } :]) [@nontail]
;;

let add_program client =
  let builder = Builder.create "add" in
  let shape = Shape.create Element_type.F32 [| 3 |] in
  let a = Op.parameter builder ~index:0 shape in
  let b = Op.parameter builder ~index:1 shape in
  let computation = Computation.build (Op.add a b) in
  expect_error (fun () -> ignore (Op.neg a));
  Executable.compile client computation
;;

let vector_add client =
  let executable = add_program client in
  let host = f32 [| 1.; 2.; 3. |] in
  let x = Buffer.of_bigarray client host in
  let y = Buffer.of_bigarray client (f32 [| 4.; 5.; 6. |]) in
  Genarray.fill host 100.;
  Stdlib.Gc.compact ();
  let output = Executable.run executable [| x; y |] in
  check32 output.(0) [| 5.; 7.; 9. |];
  check32 (Executable.run executable [| x; x |]).(0) [| 2.; 4.; 6. |];
  check32 (Executable.run executable [| y; x |]).(0) [| 5.; 7.; 9. |];
  check32 x [| 1.; 2.; 3. |];
  let copy = host32 x in
  copy.{0} <- 999.;
  check32 x [| 1.; 2.; 3. |];
  expect_error (fun () -> ignore (Buffer.to_bigarray x ~kind:float64));
  expect_error (fun () -> ignore (Executable.run executable [| x |]));
  let wrong_shape = Buffer.of_bigarray client (f32 [| 1.; 2. |]) in
  expect_error (fun () -> ignore (Executable.run executable [| x; wrong_shape |]));
  let wrong_type = Buffer.of_bigarray client (f64 [| 1.; 2.; 3. |]) in
  expect_error (fun () -> ignore (Executable.run executable [| x; wrong_type |]));
  let other = Client.cpu () in
  let foreign = Buffer.of_bigarray other (f32 [| 1.; 2.; 3. |]) in
  expect_error (fun () -> ignore (Executable.run executable [| x; foreign |]));
  check32 (Executable.run executable [| x; y |]).(0) [| 5.; 7.; 9. |]
;;

let matrix_math client =
  let builder = Builder.create "matrix" in
  let a = Op.parameter builder ~index:0 (Shape.create Element_type.F64 [| 2; 3 |]) in
  let b = Op.parameter builder ~index:1 (Shape.create Element_type.F64 [| 3; 2 |]) in
  let product = Op.dot a b in
  [%test_eq: int array] (Shape.dims (Op.shape product)) [| 2; 2 |];
  let sum = Op.reduce_sum product ~axes:[| 1 |] in
  let transposed = Op.transpose product [| 1; 0 |] in
  let flat = Op.reshape product [| 4 |] in
  let executable =
    Executable.compile client (Computation.tuple [| product; sum; transposed; flat |])
  in
  let matrix rows =
    Buffer.of_bigarray client (genarray_of_array2 (Array2.of_array float64 c_layout rows))
  in
  let results =
    Executable.run
      executable
      [| matrix [| [| 1.; 2.; 3. |]; [| 4.; 5.; 6. |] |]
       ; matrix [| [| 1.; 2. |]; [| 3.; 4. |]; [| 5.; 6. |] |]
      |]
  in
  assert (Array.length results = 4);
  let values index = Buffer.to_bigarray results.(index) ~kind:float64 in
  let product = array2_of_genarray (values 0) in
  close product.{0, 0} 22.;
  close product.{0, 1} 28.;
  close product.{1, 0} 49.;
  close product.{1, 1} 64.;
  let sum = array1_of_genarray (values 1) in
  close sum.{0} 50.;
  close sum.{1} 113.;
  let transposed = array2_of_genarray (values 2) in
  close transposed.{0, 0} 22.;
  close transposed.{0, 1} 49.;
  close transposed.{1, 0} 28.;
  close transposed.{1, 1} 64.;
  let flat = array1_of_genarray (values 3) in
  Array.iteri [| 22.; 28.; 49.; 64. |] ~f:(fun i x -> close flat.{i} x)
;;

let broadcasts_and_unary client =
  let builder = Builder.create "broadcast" in
  let x = Op.parameter builder ~index:0 (Shape.create Element_type.F32 [| 3 |]) in
  let broad = Op.broadcast_in_dim x ~dims:[| 2; 3 |] ~axes:[| 1 |] in
  let scalar = Op.scalar_f32 builder #2.0s in
  let arithmetic = Op.div (Op.sub (Op.mul broad scalar) scalar) scalar in
  let magnitude = Op.abs (Op.neg x) in
  let clipped = Op.min (Op.max x scalar) (Op.scalar_f32 builder #3.0s) in
  let identity = Op.log (Op.exp x) in
  let square_root = Op.sqrt x in
  let tanh = Op.tanh x in
  let executable =
    Executable.compile
      client
      (Computation.tuple
         [| arithmetic; magnitude; clipped; identity; square_root; tanh |])
  in
  let result =
    Executable.run executable [| Buffer.of_bigarray client (f32 [| 1.; 2.; 4. |]) |]
  in
  let matrix = array2_of_genarray (Buffer.to_bigarray result.(0) ~kind:float32) in
  for row = 0 to 1 do
    Array.iteri [| 0.; 1.; 3. |] ~f:(fun col value -> close matrix.{row, col} value)
  done;
  check32 result.(1) [| 1.; 2.; 4. |];
  check32 result.(2) [| 2.; 2.; 3. |];
  check32 result.(3) [| 1.; 2.; 4. |];
  check32 result.(4) [| 1.; Float.sqrt 2.; 2. |];
  check32 result.(5) [| Float.tanh 1.; Float.tanh 2.; Float.tanh 4. |]
;;

let decode_e4m3fn client =
  let input =
    Array.init 256 ~f:Fn.id
    |> Array1.of_array int8_unsigned c_layout
    |> genarray_of_array1
    |> Buffer.of_bigarray client
  in
  let x = Op.parameter (Builder.create "decode_e4m3fn") ~index:0 (Buffer.shape input) in
  let f = Computation.build (Op.decode_f8e4m3fn x) in
  let values =
    (Executable.run_iarray (Executable.compile client f) [: input :]).(0) |> host32
  in
  for i = 0 to 255 do
    let exponent = (i lsr 3) land 15 in
    let fraction = i land 7 in
    let sign = if i < 128 then 1. else -1. in
    let expected =
      match exponent, fraction with
      | 15, 7 -> Float.nan
      | 0, _ -> sign *. Float.of_int fraction *. 0x1p-9
      | _ -> sign *. Float.of_int (8 + fraction) *. Float.ldexp 1. (exponent - 10)
    in
    let matches =
      if Float.is_nan expected
      then Float.is_nan values.{i}
      else
        Int64.equal
          (Stdlib.Int64.bits_of_float expected)
          (Stdlib.Int64.bits_of_float values.{i})
    in
    if not matches
    then failwith [%string "Unexpected decoded E4M3FN value at byte %{i#Int}"]
  done
;;

let e5m2 client =
  let values = [| 0x1p-17; 0x1p-16; -1.375; 1.125; 500.; -60_000.; Float.infinity |] in
  let input = Buffer.of_bigarray client (f32 values) in
  let x = Op.parameter (Builder.create "e5m2") ~index:0 (Buffer.shape input) in
  let executable = Executable.compile client (Computation.build (Op.round_f8e5m2 x)) in
  let output = Executable.run_iarray executable [: input :] in
  check32 output.(0) [| 0.; 0x1p-16; -1.5; 1.; 512.; -57_344.; 57_344. |]
;;

let oxcaml_scalars client =
  let b = Builder.create "oxcaml_scalars" in
  let computation =
    Computation.tuple
      [| Op.scalar_f32 b #1.0000001s
       ; Op.scalar_f64 b #1.0000000000000002
       ; Op.scalar_s32 b #2147483647l
       ; Op.scalar_s64 b #9007199254740993L
      |]
  in
  let executable = Executable.compile client computation in
  Buffer.with_scope (fun scope ->
    let outputs = Executable.run_in scope executable [::] in
    let get kind i =
      Genarray.get (Buffer.to_bigarray (Iarray.get outputs i) ~kind) [||]
    in
    (* Test the next representable floats above one, and an integer beyond 2^53. *)
    [%test_eq: float] (get float32 0) 1.00000011920928955078125;
    [%test_eq: float] (get float64 1) 1.0000000000000002;
    [%test_eq: int32] (get int32 2) Int32.max_value;
    [%test_eq: int64] (get int64 3) 9007199254740993L)
;;

let integers_and_scalars client =
  let builder = Builder.create "integers" in
  let x = Op.parameter builder ~index:0 (Shape.create Element_type.S32 [| 2 |]) in
  let doubled = Op.mul x (Op.scalar_s32 builder #2l) in
  let converted = Op.convert doubled Element_type.F64 in
  let exact = Op.scalar_s64 builder #9007199254740993L in
  let scalar = Op.scalar_f64 builder #1.25 in
  let executable =
    Executable.compile client (Computation.tuple [| doubled; converted; exact; scalar |])
  in
  let host = genarray_of_array1 (Array1.of_array int32 c_layout [| 7l; -3l |]) in
  let output = Executable.run executable [| Buffer.of_bigarray client host |] in
  let ints = array1_of_genarray (Buffer.to_bigarray output.(0) ~kind:int32) in
  assert (Int32.(ints.{0} = 14l && ints.{1} = -6l));
  let floats = array1_of_genarray (Buffer.to_bigarray output.(1) ~kind:float64) in
  close floats.{0} 14.;
  close floats.{1} (-6.);
  [%test_eq: int64]
    (Genarray.get (Buffer.to_bigarray output.(2) ~kind:int64) [||])
    9007199254740993L;
  close (Genarray.get (Buffer.to_bigarray output.(3) ~kind:float64) [||]) 1.25;
  let host64 =
    genarray_of_array1
      (Array1.of_array int64 c_layout [| Int64.min_value; Int64.max_value |])
  in
  let copy64 =
    array1_of_genarray (Buffer.to_bigarray (Buffer.of_bigarray client host64) ~kind:int64)
  in
  assert (Int64.(copy64.{0} = min_value && copy64.{1} = max_value))
;;

let constant_and_empty client =
  let builder = Builder.create "constant" in
  let host = f32 [| 10.; 20.; 30. |] in
  let constant = Op.constant builder host in
  Genarray.fill host 999.;
  Stdlib.Gc.compact ();
  let executable = Executable.compile client (Computation.build constant) in
  check32 (Executable.run executable [||]).(0) [| 10.; 20.; 30. |];
  let builder = Builder.create "empty" in
  let x = Op.parameter builder ~index:0 (Shape.create Element_type.F32 [| 0 |]) in
  let executable = Executable.compile client (Computation.build (Op.neg x)) in
  let result = Executable.run executable [| Buffer.of_bigarray client (f32 [||]) |] in
  check32 result.(0) [||]
;;

let predicates client =
  let flags bits =
    genarray_of_array1 (Array1.of_array char c_layout (Array.map bits ~f:Char.of_int_exn))
  in
  let builder = Builder.create "predicates" in
  expect_error (fun () -> ignore (Buffer.of_bigarray client (flags [| 2 |])));
  expect_error (fun () -> ignore (Op.constant builder (flags [| 255 |])));
  let mask = Op.parameter builder ~index:0 (Shape.create Pred [| 3 |]) in
  let x = Op.parameter builder ~index:1 (Shape.create F64 [| 3 |]) in
  let zero = Op.zeros_like x in
  let negative = Op.lt x zero in
  let selected = Op.select ~mask ~on_true:x ~on_false:zero in
  let whole = Op.select ~mask:(Op.scalar_pred builder true) ~on_true:x ~on_false:zero in
  let computation =
    Computation.tuple
      [| Op.eq x zero
       ; Op.ne x zero
       ; negative
       ; Op.le x zero
       ; Op.gt x zero
       ; Op.ge x zero
       ; Op.bit_and mask negative
       ; Op.bit_or mask negative
       ; Op.bit_xor mask negative
       ; Op.bit_not mask
       ; selected
       ; whole
       ; Op.convert mask S32
      |]
  in
  let executable = Executable.compile client computation in
  let input = Buffer.of_bigarray client (flags [| 0; 1; 1 |]) in
  let values = Buffer.of_bigarray client (f64 [| -2.; 0.; 4. |]) in
  let results = Executable.run executable [| input; values |] in
  Array.iteri
    [| [| 0; 1; 0 |]
     ; [| 1; 0; 1 |]
     ; [| 1; 0; 0 |]
     ; [| 1; 1; 0 |]
     ; [| 0; 0; 1 |]
     ; [| 0; 1; 1 |]
     ; [| 0; 0; 0 |]
     ; [| 1; 1; 1 |]
     ; [| 1; 1; 1 |]
     ; [| 1; 0; 0 |]
    |]
    ~f:(fun i expected ->
      assert (Poly.equal (Shape.element_type (Buffer.shape results.(i))) Pred);
      let a = array1_of_genarray (Buffer.to_bigarray results.(i) ~kind:char) in
      Array.iteri expected ~f:(fun j bit -> assert (Char.to_int a.{j} = bit)));
  expect_error (fun () -> ignore (Buffer.to_bigarray input ~kind:int8_unsigned));
  let check_floats index expected =
    let actual = array1_of_genarray (Buffer.to_bigarray results.(index) ~kind:float64) in
    Array.iteri expected ~f:(fun i v -> close actual.{i} v)
  in
  check_floats 10 [| 0.; 0.; 4. |];
  check_floats 11 [| -2.; 0.; 4. |];
  let ints = array1_of_genarray (Buffer.to_bigarray results.(12) ~kind:int32) in
  assert (Int32.(ints.{0} = 0l && ints.{1} = 1l && ints.{2} = 1l))
;;

let narrow_integers client =
  let check kind dtype values =
    let input =
      Buffer.of_bigarray
        client
        (genarray_of_array1 (Array1.of_array kind c_layout values))
    in
    assert (Poly.equal (Element_type.of_kind kind) dtype);
    let builder = Builder.create "integer" in
    let x = Op.parameter builder ~index:0 (Buffer.shape input) in
    let program = Computation.tuple [| Op.bit_not (Op.bit_not x); Op.convert x S32 |] in
    let output = Executable.run (Executable.compile client program) [| input |] in
    let original = array1_of_genarray (Buffer.to_bigarray output.(0) ~kind) in
    let widened = array1_of_genarray (Buffer.to_bigarray output.(1) ~kind:int32) in
    Array.iteri values ~f:(fun i n ->
      assert (original.{i} = n && Int32.equal widened.{i} (Int32.of_int_exn n)))
  in
  check int8_signed S8 [| -128; 0; 127 |];
  check int8_unsigned U8 [| 0; 128; 255 |];
  check int16_signed S16 [| -32768; 0; 32767 |];
  check int16_unsigned U16 [| 0; 32768; 65535 |]
;;

let blit client =
  let storage = Array1.of_array float32 c_layout [| -1.; 0.; 0.; -1. |] in
  let dst = genarray_of_array1 (Array1.sub storage 1 2) in
  List.iter
    [ [| 1.; 2. |]; [| 3.; -4. |] ]
    ~f:(fun values ->
      Buffer.with_release
        (Buffer.of_bigarray client (f32 values))
        (fun buffer -> Buffer.blit_to_bigarray buffer ~dst);
      let expected = [| -1.; values.(0); values.(1); -1. |] in
      [%test_eq: float array] expected (Array.init 4 ~f:(fun i -> storage.{i})))
;;

let half_precision client =
  let bits =
    genarray_of_array1 (Array1.of_array int16_unsigned c_layout [| 0x3f80; 0xc020 |])
  in
  let input = Buffer.of_bf16_bits client bits in
  let builder = Builder.create "half_precision" in
  let x = Op.parameter builder ~index:0 (Shape.create BF16 [| 2 |]) in
  let doubled = Op.add x (Op.constant_bf16_bits builder bits) in
  let half = Op.convert doubled F16 in
  (* XLA's default CUDA optimizations can elide a narrowing conversion followed
     immediately by a widening conversion. Exercise halfway cases. *)
  let y = Op.parameter builder ~index:1 (Shape.create_iarray F32 [: 2 :]) in
  let rounded = Op.convert (Op.convert y BF16) F32 in
  let program =
    Computation.tuple_iarray [: doubled; half; Op.convert half F32; rounded :]
  in
  let halfway = Buffer.of_bigarray client (f32 [| 1.00390625; 1.01171875 |]) in
  let result =
    Executable.run_iarray (Executable.compile client program) [: input; halfway :]
  in
  assert (Poly.equal (Shape.element_type (Buffer.shape result.(1))) F16);
  let host = Buffer.to_bigarray result.(1) ~kind:float16 in
  let input16 = Buffer.of_bigarray client host in
  let b = Builder.create "float16" in
  let x = Op.parameter b ~index:0 (Buffer.shape input16) in
  let add = Computation.build (Op.add x (Op.constant b host)) in
  let out = Executable.run (Executable.compile client add) [| input16 |] in
  let f16 = array1_of_genarray (Buffer.to_bigarray out.(0) ~kind:float16) in
  close f16.{0} 4.;
  close f16.{1} (-10.);
  check32 result.(2) [| 2.; -5. |];
  check32 result.(3) [| 1.; 1.015625 |];
  let bits = array1_of_genarray (Buffer.to_bf16_bits result.(0)) in
  assert (bits.{0} = 0x4000 && bits.{1} = 0xc0a0);
  expect_error (fun () -> ignore (Buffer.to_bigarray result.(0) ~kind:int16_unsigned));
  expect_error (fun () -> ignore (Buffer.to_bf16_bits result.(1)))
;;

let math client =
  let builder = Builder.create "math" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| 3 |]) in
  let results =
    Computation.tuple
      [| Op.sin x
       ; Op.cos x
       ; Op.expm1 x
       ; Op.log1p x
       ; Op.rsqrt x
       ; Op.erf x
       ; Op.pow x (Op.scalar_f32 builder #2.0s)
      |]
  in
  let values = [| 0.25; 1.; 2. |] in
  let result =
    Executable.run
      (Executable.compile client results)
      [| Buffer.of_bigarray client (f32 values) |]
  in
  Array.iteri
    [| Float.sin
     ; Float.cos
     ; Float.expm1
     ; Float.log1p
     ; (fun x -> 1. /. Float.sqrt x)
     ; Stdlib.Float.erf
     ; (fun x -> x *. x)
    |]
    ~f:(fun i f -> check32 result.(i) (Array.map values ~f))
;;

let fox_graph client =
  let b = Builder.create "fox" in
  let a = Op.parameter b ~index:0 (Shape.create F64 [| 3; 2 |]) in
  let v = Op.parameter b ~index:1 (Shape.create F64 [| 2 |]) in
  let logits = Op.matmul a v in
  let totals = Op.reduce_sum ~keep_dims:true a ~axes:[| -1 |] in
  let program =
    Computation.tuple [| Op.sigmoid logits; totals; Op.transpose a [| 1; 0 |] |]
  in
  let hlo = Computation.to_hlo_text program in
  assert (String.is_prefix ~prefix:"HloModule fox" hlo);
  [%test_eq: string] (Computation.to_hlo_text program) hlo;
  let matrix =
    genarray_of_array2
      (Array2.of_array
         float64
         c_layout
         [| [| -1000.; 1. |]; [| 0.; 2. |]; [| 1000.; 3. |] |])
  in
  let result =
    Executable.run
      (Executable.compile client program)
      [| Buffer.of_bigarray client matrix; Buffer.of_bigarray client (f64 [| 1.; 0. |]) |]
  in
  let host i = Buffer.to_bigarray result.(i) ~kind:float64 in
  let p = array1_of_genarray (host 0)
  and s = array2_of_genarray (host 1) in
  let t = array2_of_genarray (host 2) in
  [%test_eq: int array] (Shape.dims (Buffer.shape result.(1))) [| 3; 1 |];
  Array.iteri [| 0.; 0.5; 1. |] ~f:(fun i y -> close p.{i} y);
  Array.iteri [| -999.; 2.; 1003. |] ~f:(fun i y -> close s.{i, 0} y);
  for i = 0 to 2 do
    for j = 0 to 1 do
      close t.{j, i} (Genarray.get matrix [| i; j |])
    done
  done
;;

let invalid_attention () =
  let module A = Op.Cudnn_attention in
  let builder = Builder.create "invalid_attention" in
  let parameter ~index type_ dims =
    Op.parameter builder ~index (Shape.create_iarray type_ dims)
  in
  let dims = [: 1; 64; 3; 2; 64 :] in
  let qkv = parameter ~index:0 BF16 dims in
  let wrong_type = parameter ~index:1 F32 dims in
  let wrong_count = parameter ~index:2 BF16 [: 1; 64; 2; 2; 64 :] in
  let wrong_depth = parameter ~index:3 BF16 [: 1; 64; 3; 2; 7 :] in
  List.iter [ wrong_type; wrong_count; wrong_depth ] ~f:(fun x ->
    expect_error (fun () -> ignore (A.forward x)));
  let seed = Op.scalar_s64 builder #1L in
  (* These two rates fall in (0,1) but round to 0 or 1 at cuDNN precision. *)
  List.iter
    [ 1e-80; 1. -. 1e-12 ]
    ~f:(fun rate ->
      expect_error (fun () -> ignore (A.forward ~dropout:(~rate, ~seed) qkv)));
  let seed = parameter ~index:4 S64 [: 1 :] in
  expect_error (fun () -> ignore (A.forward ~dropout:(~rate:0.2, ~seed) qkv));
  let call = A.forward qkv in
  expect_error (fun () -> ignore (A.backward call ~cotangent:qkv));
  let singleton = parameter ~index:5 BF16 [: 1; 1; 3; 2; 64 :] in
  let call = A.forward singleton in
  expect_error (fun () -> ignore (A.backward call ~cotangent:(A.output call)))
;;

let invalid_graphs () =
  let dims = [| 2; 3 |] in
  let s = Shape.create Element_type.F32 dims in
  dims.(0) <- 99;
  let copy = Shape.dims s in
  copy.(0) <- 99;
  [%test_eq: int array] (Shape.dims s) [| 2; 3 |];
  assert (Shape.num_elements s = 6);
  expect_error (fun () -> ignore (Shape.create Element_type.F32 [| -1 |]));
  expect_error (fun () -> ignore (Shape.create Element_type.F64 [| Int.max_value |]));
  expect_error (fun () -> ignore (Shape.create Element_type.F32 (Array.create ~len:17 1)));
  expect_error (fun () -> ignore (Element_type.of_kind int));
  expect_error (fun () -> ignore (Builder.create "bad\000name"));
  let a = Builder.create "a"
  and b = Builder.create "b" in
  let x = Op.scalar_f32 a #1.0s
  and y = Op.scalar_f32 b #2.0s in
  expect_error (fun () -> ignore (Op.add x y));
  expect_error (fun () ->
    ignore (Op.select ~mask:(Op.scalar_pred a false) ~on_true:x ~on_false:y));
  expect_error (fun () -> ignore (Op.sigmoid (Op.scalar_s32 a #1l)));
  expect_error (fun () -> ignore (Op.reduce_sum (Op.scalar_pred a true) ~axes:[||]));
  expect_error (fun () -> ignore (Computation.tuple [| x; y |]));
  expect_error (fun () -> ignore (Computation.tuple [||]));
  let builder = Builder.create "axes" in
  let x = Op.parameter builder ~index:0 s in
  expect_error (fun () -> ignore (Op.transpose x [| 0; 0 |]));
  expect_error (fun () -> ignore (Op.transpose x [| 2; 0 |]));
  expect_error (fun () -> ignore (Op.reduce_sum x ~axes:[| 0; 0 |]));
  expect_error (fun () -> ignore (Op.reduce_sum x ~axes:[| 1; -1 |]));
  expect_error (fun () -> ignore (Op.reduce_sum x ~axes:[| -3 |]));
  expect_error (fun () ->
    ignore (Op.broadcast_in_dim x ~dims:[| 2; 2; 3 |] ~axes:[| 2; 1 |]));
  let bad = Builder.create "incompatible" in
  let p = Op.parameter bad ~index:0 (Shape.create Element_type.F32 [| 2 |]) in
  let q = Op.parameter bad ~index:1 (Shape.create Element_type.F32 [| 3 |]) in
  expect_error (fun () -> ignore (Op.add p q));
  let gap = Builder.create "gap" in
  let p = Op.parameter gap ~index:1 (Shape.create Element_type.F32 [||]) in
  expect_error (fun () -> ignore (Computation.build p))
;;

let weak value =
  let reference = Stdlib.Weak.create 1 in
  Stdlib.Weak.set reference 0 (Some value);
  reference
;;

let[@inline never] make_retained_client () =
  let client = Client.cpu () in
  add_program client, Buffer.of_bigarray client (f32 [| 1.; 2.; 3. |]), weak client
;;

let[@inline never] make_retained_builder () =
  let builder = Builder.create "retained_builder" in
  Op.constant builder (f32 [| 1.; 2.; 3. |]), weak builder
;;

let[@inline never] make_independent_output () =
  let executable, input, client = make_retained_client () in
  (Executable.run executable [| input; input |]).(0), weak executable, client
;;

let concurrent_runs executable input =
  let errors = Array.create ~len:4 None in
  let threads =
    Array.init 4 ~f:(fun index ->
      Thread.create
        (fun () ->
          try
            for _ = 1 to 10 do
              check32 (Executable.run executable [| input; input |]).(0) [| 2.; 4.; 6. |];
              Stdlib.Gc.full_major ()
            done
          with
          | exn -> errors.(index) <- Some exn)
        ())
  in
  Array.iter threads ~f:Thread.join;
  Array.iter errors ~f:(Option.iter ~f:raise)
;;

let lifetimes_and_threads () =
  let operation, builder = make_retained_builder () in
  Stdlib.Gc.compact ();
  assert (Option.is_none (Stdlib.Weak.get builder 0));
  let computation = Computation.build operation in
  Stdlib.Gc.compact ();
  let client = Client.cpu () in
  let constant = Executable.compile client computation in
  check32 (Executable.run constant [||]).(0) [| 1.; 2.; 3. |];
  let executable, input, client_reference = make_retained_client () in
  Stdlib.Gc.compact ();
  assert (Option.is_none (Stdlib.Weak.get client_reference 0));
  concurrent_runs executable input;
  let output, executable_reference, client_reference = make_independent_output () in
  Stdlib.Gc.compact ();
  assert (Option.is_none (Stdlib.Weak.get executable_reference 0));
  assert (Option.is_none (Stdlib.Weak.get client_reference 0));
  check32 output [| 2.; 4.; 6. |]
;;

let ragged_dot client =
  let module R = Op.Ragged_dot in
  let builder = Builder.create "ragged" in
  let parameter index typ dims =
    Op.parameter builder ~index (Shape.create_iarray typ dims)
  in
  let ids = parameter 0 S64 [: 3 :] in
  let x = parameter 1 F32 [: 3; 2 :] in
  let w = parameter 2 F32 [: 3; 2; 1 :] in
  let dy = parameter 3 F32 [: 3; 1 :] in
  let groups = R.of_ids builder ~groups:3 ids in
  let flat n op = Op.reshape_iarray op [: n :] in
  let executable =
    Computation.tuple_iarray
      [: R.matmul groups ~lhs:x ~rhs:w |> flat 3
       ; R.matmul_transposed groups ~lhs:dy ~rhs:w |> flat 6
       ; R.outer_sum groups ~lhs:x ~rhs:dy |> flat 6
      :]
    |> Executable.compile client
  in
  let run ids ~output ~d_input ~d_weight =
    Buffer.with_scope (fun scope ->
      let input dims values = exclave_
        Buffer.of_bigarray_in scope client (reshape (f32 values) dims)
      in
      let ids = genarray_of_array1 (Array1.of_array int64 c_layout ids) in
      let args =
        stack_
          [: Buffer.of_bigarray_in scope client ids
           ; input [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |]
           ; input [| 3; 2; 1 |] [| 1.; 2.; 4.; 5.; 7.; 8. |]
           ; input [| 3; 1 |] [| 3.; 5.; 7. |]
          :]
      in
      let results = Executable.run_in scope executable args in
      let check i expected =
        let actual = array1_of_genarray (Buffer.to_bigarray results.:(i) ~kind:float32) in
        Array.iteri expected ~f:(fun i value -> close actual.{i} value)
      in
      check 0 output;
      check 1 d_input;
      check 2 d_weight [@nontail])
  in
  (* Only the histogram matters. Empty groups contribute zero to d_weight. *)
  run
    [| 2L; 0L; 0L |]
    ~output:[| 5.; 11.; 83. |]
    ~d_input:[| 3.; 6.; 5.; 10.; 49.; 56. |]
    ~d_weight:[| 18.; 26.; 0.; 0.; 35.; 42. |];
  run
    [| 1L; 1L; 1L |]
    ~output:[| 14.; 32.; 50. |]
    ~d_input:[| 12.; 15.; 20.; 25.; 28.; 35. |]
    ~d_weight:[| 0.; 0.; 53.; 68.; 0.; 0. |];
  run
    [| Int64.min_value; 2L; Int64.max_value |]
    ~output:[| 5.; 53.; 83. |]
    ~d_input:[| 3.; 6.; 35.; 40.; 49.; 56. |]
    ~d_weight:[| 3.; 6.; 0.; 0.; 50.; 62. |]
;;

let nvfp4 client =
  let m = 128
  and n = 256
  and k = 128 in
  let b = Builder.create "nvfp4" in
  let matrix index ~rows ~cols =
    Op.parameter b ~index (Shape.create_iarray F32 [: rows; cols :])
  in
  let dot =
    Op.nvfp4_dot
      ~lhs:(matrix 0 ~rows:m ~cols:k)
      ~rhs:(matrix 1 ~rows:n ~cols:k)
      ~lhs_scales:(matrix 2 ~rows:m ~cols:(k / 16))
      ~rhs_scales:(matrix 3 ~rows:n ~cols:(k / 16))
      ~scale:(Op.parameter b ~index:4 (Shape.create_iarray F32 [::]))
  in
  let upload ~rows ~cols f =
    let a = Array2.create float32 c_layout rows cols in
    for i = 0 to rows - 1 do
      for j = 0 to cols - 1 do
        a.{i, j} <- f ~row:i ~col:j
      done
    done;
    Buffer.of_bigarray client (genarray_of_array2 a)
  in
  (* Nonuniform block scales expose swaps of neighboring blocks or rows. *)
  let x ~row ~col = Float.of_int (((row + col) % 5) - 2) in
  let w ~row ~col = Float.of_int (((row + (2 * col)) % 7) - 3) in
  let sx ~row ~col = Float.of_int (1 + ((row + (2 * col)) % 6)) in
  let sw ~row ~col = Float.of_int (1 + ((row + (3 * col)) % 4)) in
  let scale = 0.125 in
  let outputs =
    Executable.run_iarray
      (Executable.compile client (Computation.build dot))
      [: upload ~rows:m ~cols:k x
       ; upload ~rows:n ~cols:k w
       ; upload ~rows:m ~cols:(k / 16) sx
       ; upload ~rows:n ~cols:(k / 16) sw
       ; Buffer.of_bigarray
           client
           (genarray_of_array0 (Array0.of_value float32 c_layout scale))
      :]
  in
  let y = array2_of_genarray (Buffer.to_bigarray outputs.(0) ~kind:float32) in
  for i = 0 to m - 1 do
    for j = 0 to n - 1 do
      let sum = ref 0. in
      for col = 0 to k - 1 do
        let block = col / 16 in
        sum
        := !sum
           +. (x ~row:i ~col
               *. w ~row:j ~col
               *. sx ~row:i ~col:block
               *. sw ~row:j ~col:block)
      done;
      close y.{i, j} (!sum *. scale)
    done
  done
;;

let packed_nvfp4 client =
  let m = 128
  and n = 256
  and k = 128 in
  let b = Builder.create "packed_nvfp4" in
  let matrix index kind ~rows ~cols =
    Op.parameter b ~index (Shape.create_iarray kind [: rows; cols :])
  in
  let dot =
    Op.packed_nvfp4_dot
      ~lhs:(matrix 0 U8 ~rows:m ~cols:(k / 2))
      ~rhs:(matrix 1 U8 ~rows:n ~cols:(k / 2))
      ~lhs_scales:(matrix 2 F32 ~rows:m ~cols:(k / 16))
      ~rhs_scales:(matrix 3 F32 ~rows:n ~cols:(k / 16))
      ~scale:(Op.parameter b ~index:4 (Shape.create_iarray F32 [::]))
  in
  let upload kind ~rows ~cols f =
    let a = Array2.create kind c_layout rows cols in
    for i = 0 to rows - 1 do
      for j = 0 to cols - 1 do
        a.{i, j} <- f ~row:i ~col:j
      done
    done;
    Buffer.of_bigarray client (genarray_of_array2 a)
  in
  (* Each byte occurs on the left. The rows on the right pick each column once with a
     positive sign and once with a negative sign. *)
  let bytes ~row ~col = ((2 * row) + col) land 255 in
  let pick ~row ~col =
    let j = row % k in
    if col <> j / 2 then 0 else (if row < k then 2 else 10) lsl (4 * (j % 2))
  in
  let sx ~row ~col = Float.of_int (1 + ((row + (2 * col)) % 6)) in
  let sw ~row ~col = Float.of_int (1 + ((row + (3 * col)) % 4)) in
  let scale = 0.125 in
  let outputs =
    Executable.run_iarray
      (Executable.compile client (Computation.build dot))
      [: upload int8_unsigned ~rows:m ~cols:(k / 2) bytes
       ; upload int8_unsigned ~rows:n ~cols:(k / 2) pick
       ; upload float32 ~rows:m ~cols:(k / 16) sx
       ; upload float32 ~rows:n ~cols:(k / 16) sw
       ; Buffer.of_bigarray
           client
           (genarray_of_array0 (Array0.of_value float32 c_layout scale))
      :]
  in
  let y = array2_of_genarray (Buffer.to_bigarray outputs.(0) ~kind:float32) in
  let magnitude = [| 0.; 0.5; 1.; 1.5; 2.; 3.; 4.; 6. |] in
  for i = 0 to m - 1 do
    for j = 0 to n - 1 do
      let column = j % k in
      let code = bytes ~row:i ~col:(column / 2) lsr (4 * (column % 2)) in
      let value = magnitude.(code land 7) in
      let signed = if Bool.equal (code land 8 = 0) (j < k) then value else -.value in
      let col = column / 16 in
      close y.{i, j} (signed *. sx ~row:i ~col *. sw ~row:j ~col *. scale)
    done
  done
;;

let nvfp4_precision client =
  (* Each row of the left operand sums to +/-257. Multiplying by 513/4096 before rounding
     gives +/-32.25. Rounding either the scale or the dot to BF16 first would instead give
     +/-32. *)
  let rows = 128 in
  let cols = 64 in
  let lhs = Array2.create int8_unsigned c_layout rows cols in
  let rhs = Array2.create int8_unsigned c_layout rows cols in
  Array2.fill rhs 0x22;
  for i = 0 to rows - 1 do
    for j = 0 to cols - 1 do
      let sign = if i % 2 = 0 then 0 else 0x88 in
      lhs.{i, j} <- (sign lor if j = 0 then 0x45 else 0x44)
    done
  done;
  let scale = 513. /. 4096. in
  let run ~keep_f32 =
    let b = Builder.create "nvfp4_precision" in
    let matrix index = Op.parameter b ~index (Shape.create_iarray U8 [: rows; cols :]) in
    let scales =
      Op.broadcast_in_dim_iarray
        (Op.scalar_f32 b #1.0s)
        ~dims:[: rows; cols / 8 :]
        ~axes:[::]
    in
    let dot =
      Op.packed_nvfp4_dot
        ~lhs:(matrix 0)
        ~rhs:(matrix 1)
        ~lhs_scales:scales
        ~rhs_scales:scales
        ~scale:(Op.parameter b ~index:2 (Shape.create_iarray F32 [::]))
    in
    let rounded = Op.convert dot BF16 in
    let computation =
      match keep_f32 with
      | true -> Computation.tuple_iarray [: rounded; dot :]
      | false -> Computation.build rounded
    in
    let results =
      Executable.run_iarray
        (Executable.compile client computation)
        [: Buffer.of_bigarray client (genarray_of_array2 lhs)
         ; Buffer.of_bigarray client (genarray_of_array2 rhs)
         ; Buffer.of_bigarray
             client
             (genarray_of_array0 (Array0.of_value float32 c_layout scale))
        :]
    in
    let bits = array2_of_genarray (Buffer.to_bf16_bits results.(0)) in
    for i = 0 to rows - 1 do
      let expected = if i % 2 = 0 then 0x4201 else 0xc201 in
      for j = 0 to rows - 1 do
        let actual = bits.{i, j} in
        if actual <> expected
        then
          raise_s
            [%message
              "NVFP4 BF16 output mismatch"
                ~row:(i : int)
                ~column:(j : int)
                (expected : int)
                (actual : int)]
      done
    done;
    match keep_f32 with
    | false -> ()
    | true ->
      let full = array2_of_genarray (Buffer.to_bigarray results.(1) ~kind:float32) in
      for i = 0 to rows - 1 do
        let expected = (if i % 2 = 0 then 257. else -257.) *. scale in
        for j = 0 to rows - 1 do
          close full.{i, j} expected
        done
      done
  in
  run ~keep_f32:false;
  run ~keep_f32:true
;;

let cross_backend gpu =
  let b = Builder.create "shared_computation" in
  let x = Op.parameter b ~index:0 (Shape.create F32 [| 3 |]) in
  let program = Computation.build (Op.add x x) in
  let input client = Buffer.of_bigarray client (f32 [| 1.; 2.; 3. |]) in
  let cpu = Client.cpu () in
  let run client =
    (Executable.run (Executable.compile client program) [| input client |]).(0)
  in
  let expected = host32 (run cpu) in
  check32 (run gpu) (Array.init 3 ~f:(fun i -> expected.{i}));
  concurrent_runs (add_program gpu) (input gpu)
;;

let () =
  let argv = Sys.get_argv () in
  let mode = if Array.length argv > 1 then argv.(1) else "" in
  match mode with
  | "--cpu-baseline" ->
    let client = Client.cpu () in
    vector_add client;
    matrix_math client;
    Stdlib.print_endline "CPU baseline passed"
  | "--missing-backend" ->
    let shape = Shape.create F32 [| 2; 3 |] in
    assert (Shape.num_elements shape = 6);
    expect_error (fun () -> ignore (Client.cpu ()));
    Stdlib.print_endline "Missing backend: passed"
  | "--loader-errors" ->
    expect_error (fun () -> Backend.load "/does/not/exist/libopenxla.so");
    expect_error (fun () -> Backend.load "libc.so.6");
    Backend.load (Sys.getenv_exn "OPENXLA_LIBRARY");
    expect_error (fun () -> ignore (Client.gpu ~plugin:"/does/not/exist/plugin.so" ()));
    expect_error (fun () ->
      ignore (Client.plugin ~name:"mtl" ~path:"/does/not/exist/plugin.dylib" ()));
    expect_error (fun () ->
      ignore (Client.metal ~plugin:"/does/not/exist/plugin.dylib" ()));
    expect_error (fun () -> ignore (Client.gpu ~device:(-1) ()));
    expect_error (fun () -> ignore (Client.gpu ~memory_fraction:Float.nan ()));
    expect_error (fun () -> ignore (Client.gpu ~memory_fraction:1.1 ()));
    ignore (Client.cpu ());
    expect_error (fun () -> Backend.load "/different/backend.so");
    Stdlib.print_endline "Loader errors: passed"
  | "--gpu-deterministic-attention" ->
    Attention.run (Client.gpu ~memory_fraction:0.1 ()) ~deterministic:true;
    Stdlib.print_endline "Deterministic cuDNN causal attention: passed"
  | "--bytecode-smoke" ->
    let client = Client.cpu () in
    vector_add client;
    tuple_barrier client;
    ignore (triton_program ());
    oxcaml_scalars client;
    Metadata.run client;
    Indexing.run client;
    Indexing.sorting client;
    Donation.run client;
    Stdlib.print_endline "Bytecode bindings: passed"
  | mode ->
    let gpu = String.equal mode "--gpu" in
    let client =
      match gpu with
      | false -> Client.cpu ()
      | true ->
        let device = if Array.length argv > 2 then Int.of_string argv.(2) else 0 in
        let client = Client.gpu ~device ~memory_fraction:0.1 () in
        [%test_eq: string] (String.lowercase (Client.platform_name client)) "cuda";
        (match Client.cuda_capability client with
         | None -> failwith "Expected a compute capability from the bundled CUDA plugin"
         | Some { major; minor } ->
           Stdlib.Printf.printf "CUDA compute capability %d.%d\n%!" major minor);
        assert (Client.device_count client = 1);
        client
    in
    Stdlib.print_endline
      [%string "Running on %{Client.platform_name client} (%{Client.device_kind client})"];
    assert (Client.device_count client >= 1);
    let tests =
      [ ("vector addition and executable reuse", fun () -> vector_add client)
      ; ("matrix multiplication, transpose and reductions", fun () -> matrix_math client)
      ; ("batched matrix products and vectors", fun () -> Batched.run client)
      ; ("dot and matmul precision", fun () -> Batched.precision client)
      ; ("BF16 matrix products with F32 results", fun () -> Batched.bf16 client)
      ; ("structured control flow", fun () -> Control_flow.run client)
      ; ("tuple optimization barrier", fun () -> tuple_barrier client)
      ; ( "slicing, concatenation, index selection and addition"
        , fun () -> Indexing.run client )
      ; ("stable sorting and iota", fun () -> Indexing.sorting client)
      ; ("dynamic slice updates", fun () -> Indexing.dynamic_update client)
      ; ("reductions and stable softmax", fun () -> Reductions.run client)
      ; ("immutable metadata and borrowed arguments", fun () -> Metadata.run client)
      ; ("buffer scopes, retain and release", fun () -> Ownership.run client)
      ; ("buffer donation and copy protection", fun () -> Donation.run client)
      ; ("concurrent domains and release", fun () -> Domains.run client)
      ; ("broadcasts and arithmetic", fun () -> broadcasts_and_unary client)
      ; ("OxCaml scalar constants", fun () -> oxcaml_scalars client)
      ; ("integer precision and scalars", fun () -> integers_and_scalars client)
      ; ("constants and empty tensors", fun () -> constant_and_empty client)
      ; ("comparisons, predicates and selection", fun () -> predicates client)
      ; ("signed and unsigned integers", fun () -> narrow_integers client)
      ; ("reuse a host buffer", fun () -> blit client)
      ; ("float16 and bfloat16", fun () -> half_precision client)
      ; ("E4M3FN byte decoding", fun () -> decode_e4m3fn client)
      ; ("saturating FP8 E5M2", fun () -> e5m2 client)
      ; ("math functions", fun () -> math client)
      ; ("Fox-style graph and HLO", fun () -> fox_graph client)
      ; "invalid graphs", invalid_graphs
      ; "invalid packed attention", invalid_attention
      ; "native lifetimes and concurrent execution", lifetimes_and_threads
      ]
    in
    let tests =
      match gpu with
      | false ->
        ("Triton graph validation", fun () -> ignore (triton_program ())) :: tests
      | true ->
        ("device memory release", fun () -> Ownership.device_memory client)
        :: ("ragged matrix products and transposes", fun () -> ragged_dot client)
        :: ("NVFP4 block-scaled product", fun () -> nvfp4 client)
        :: ("Packed NVFP4 product", fun () -> packed_nvfp4 client)
        :: ("NVFP4 output precision", fun () -> nvfp4_precision client)
        :: ("cuDNN causal attention", fun () -> Attention.run client ~deterministic:false)
        :: ("Triton kernel execution", fun () -> triton_run client)
        :: ( "cross-backend compilation and GPU concurrency"
           , fun () -> cross_backend client )
        :: tests
    in
    List.iter tests ~f:(fun (name, run) ->
      run ();
      Stdlib.print_endline [%string "%{name}: passed"])
;;
