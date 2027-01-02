open! Core
open! Ox
open! Fox_core
open! Expect_test_helpers_core
module T = Tensor.Typed

let%expect_test "choose each row once, including when there are no columns" =
  let make ~columns =
    let rows = Queue.create () in
    let t =
      T.I64.init_rows ~rows:2 ~columns ~f:(fun ~row ->
        Queue.enqueue rows row;
        fun ~column -> I64.of_int ((10 * row) + column))
    in
    print_s [%message (Queue.to_list rows : int list) (T.dims t : int iarray)];
    t
  in
  let t = make ~columns:3 in
  print_s [%sexp (t : int64 T.t)];
  [%expect
    {|
    (("Queue.to_list rows" (0 1))
     ("T.dims t"           (2 3)))
    ((0  1  2)
     (10 11 12))
    |}];
  ignore (make ~columns:0 : int64 T.t);
  [%expect {|
    (("Queue.to_list rows" (0 1))
     ("T.dims t"           (2 0)))
    |}]
;;

let%expect_test "boxed and unboxed access share storage at every rank" =
  let x = Float32.one_ulp `Up 1.0s in
  print_endline "(rank boxed unboxed filled)";
  for rank = 0 to 5 do
    let dims = Iarray.init rank ~f:(fun i -> i + 1) in
    let last = Iarray.map dims ~f:Int.pred in
    let t : float32 T.t = T.F32.create ~dims #1.0s in
    T.F32.set t last (F32.unbox x);
    let boxed = T.get t last in
    T.set t last 2.0s;
    let y : f32 = T.F32.get t last in
    T.F32.fill t #3.0s;
    let filled = T.get t last in
    T.iter t ~f:(fun value -> require (Float32.equal filled value));
    print_s
      [%sexp ((rank, boxed, F32.box y, filled) : int * Float32.t * Float32.t * Float32.t)]
  done;
  [%expect
    {|
    (rank boxed unboxed filled)
    (0 1.00000012 2 3)
    (1 1.00000012 2 3)
    (2 1.00000012 2 3)
    (3 1.00000012 2 3)
    (4 1.00000012 2 3)
    (5 1.00000012 2 3)
    |}]
;;

let[@zero_alloc] [@inline never] update t ~row ~column =
  let index = stack_ [: row; column :] in
  T.I64.set t index (I64.succ (T.I64.get t index)) [@nontail]
;;

let%expect_test "native indexing accepts stack-allocated indices" =
  let t = T.I64.create ~dims:[: 2; 3 :] #0L in
  update t ~row:1 ~column:2;
  print_s [%sexp (t : int64 T.t)];
  [%expect {|
    ((0 0 0)
     (0 0 1))
    |}]
;;

let%expect_test "unboxed scalars retain precision across a Value round trip" =
  let f32 : f32 = #16_777_216.s in
  let f64 : f64 = #16_777_217. in
  let i64 : i64 = #9_007_199_254_740_993L in
  let round_trip t = Value.of_typed_tensor t |> Value.to_typed_tensor_exn (T.type_ t) in
  let x : f32 = T.F32.of_lit f32 |> round_trip |> T.F32.item in
  let y : f64 = T.F64.of_lit f64 |> round_trip |> T.F64.item in
  let z : i64 = T.I64.of_lit i64 |> round_trip |> T.I64.item in
  print_s
    [%message
      ""
        ~single:(F32.box x : Float32.t)
        ~double:(F64.box y : float)
        ~integer:(I64.box z : int64)];
  [%expect
    {|
    ((single  16777216)
     (double  16777217)
     (integer 9007199254740993))
    |}]
;;

let%expect_test "unboxed iarrays are copied in row-major order" =
  let v : i64 iarray = [: I64.min_value; #9_007_199_254_740_993L; I64.max_value :] in
  let t = T.I64.of_iarray v in
  let snapshot : i64 iarray = T.I64.to_iarray t in
  T.I64.fill t #0L;
  let snapshot = List.init (Iarray.length snapshot) ~f:(fun i -> I64.box snapshot.:(i)) in
  print_s [%message (snapshot : int64 list) (t : int64 T.t)];
  [%expect
    {|
    ((snapshot (-9223372036854775808 9007199254740993 9223372036854775807))
     (t (0 0 0)))
    |}];
  let t =
    T.F64.init ~dims:[: 2; 3 :] ~f:(fun index ->
      F64.of_int ((10 * index.:(0)) + index.:(1)))
  in
  let row = T.left_slice t ~indices:[: 1 :] in
  let part = T.sub_left t ~pos:1 ~len:1 in
  T.F64.set row [: 1 :] #4.5;
  let flat : f64 iarray = T.F64.to_iarray t in
  let flat = List.init (Iarray.length flat) ~f:(fun i -> F64.box flat.:(i)) in
  print_s
    [%message
      ""
        ~part:(F64.box (T.F64.get part [: 0; 1 :]) : float)
        ~original:(T.get t [: 1; 1 :] : float)
        (flat : float list)];
  [%expect
    {|
    ((part     4.5)
     (original 4.5)
     (flat (0 1 2 10 4.5 12)))
    |}]
;;

let%expect_test "unboxed maps and indexed iteration preserve shape and visit each element"
  =
  let module U = T.F32 in
  let a = U.of_iarray [: #2.s; #4.s :] in
  let b = U.map a ~f:(fun x -> F32.mul x #3.s) in
  let c = U.map2 a b ~f:F32.add in
  let d = U.mapi c ~f:(fun i x -> F32.add x (F32.of_int i.:(0))) in
  U.iteri d ~f:(fun index x ->
    print_s
      [%message
        (index : int iarray)
          ~unboxed:(F32.box x : Float32.t)
          ~boxed:(T.get d index : Float32.t)]);
  [%expect
    {|
    ((index (0))
     (unboxed 8)
     (boxed   8))
    ((index (1))
     (unboxed 17)
     (boxed   17))
    |}];
  let flat : f32 iarray = U.to_iarray d in
  print_s
    [%sexp
      (List.init (Iarray.length flat) ~f:(fun i -> F32.box flat.:(i)) : Float32.t list)];
  [%expect {| (8 17) |}];
  let matrix = U.create ~dims:[: 1; 2 :] #0.s in
  require_does_raise (fun () -> U.map2 a matrix ~f:F32.add);
  [%expect {| ("Tensor.map2: dims mismatch" (dims1 (2)) (dims2 (1 2))) |}]
;;

let%expect_test "empty tensors skip callbacks and fail invalid accesses" =
  let module U = T.I64 in
  let dims = [: 2; 0; 3 :] in
  let t =
    U.init ~dims ~f:(fun _ ->
      print_endline "unexpected init";
      #0L)
  in
  U.iter t ~f:(fun _ -> failwith "empty iter");
  U.iteri t ~f:(fun _ _ -> failwith "empty iteri");
  print_s
    [%message
      "" ~dims:(T.dims t : int iarray) ~length:(Iarray.length (U.to_iarray t) : int)];
  [%expect {| ((dims (2 0 3)) (length 0)) |}];
  require_does_raise (fun () -> I64.box (U.get t [: 0; 0; 0 :]));
  [%expect {| (Invalid_argument "Tensor: index out of bounds") |}];
  let t = U.create ~dims:[: 2; 2 :] #0L in
  require_does_raise (fun () -> I64.box (U.item t));
  [%expect {| ("Tensor.item: dims > 0" (dims (2 2))) |}];
  (* These row and column indices would alias valid elements if we only checked the
     flattened offset. *)
  let get index = require_does_raise (fun () -> I64.box (U.get t index)) in
  let set index = require_does_raise (fun () -> U.set t index #1L) in
  get [: 0; 2 :];
  [%expect {| (Invalid_argument "Tensor: index out of bounds") |}];
  set [: 0; 2 :];
  [%expect {| (Invalid_argument "Tensor: index out of bounds") |}];
  get [: 1; -1 :];
  [%expect {| (Invalid_argument "Tensor: index out of bounds") |}];
  set [: 1; -1 :];
  [%expect {| (Invalid_argument "Tensor: index out of bounds") |}];
  get [: 0 :];
  [%expect {| (Invalid_argument "Tensor: wrong number of indices") |}];
  set [: 0 :];
  [%expect {| (Invalid_argument "Tensor: wrong number of indices") |}];
  get [: 0; 0; 0 :];
  [%expect {| (Invalid_argument "Tensor: wrong number of indices") |}];
  set [: 0; 0; 0 :];
  [%expect {| (Invalid_argument "Tensor: wrong number of indices") |}]
;;

let%expect_test "unboxed constants and results retain their precision across jit" =
  let f x =
    match Value.type_ x with
    | T Float32 -> Value.add x (Value.of_f32 #1.25s)
    | T Float -> Value.add x (Value.of_f64 #1.)
    | T Int64 -> Value.of_i64 #9_007_199_254_740_993L
    | T Bfloat16 | T Bool -> x
  in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let single = run (Value.of_f32 #2.25s) in
  let double = run (Value.of_f64 #16_777_216.) in
  let integer = run (Value.of_i64 #1L) in
  print_s
    [%message
      ""
        ~single:(F32.box (Value.to_f32_exn single) : Float32.t)
        ~double:(F64.box (Value.to_f64_exn double) : float)
        ~integer:(I64.box (Value.to_i64_exn integer) : int64)];
  [%expect
    {|
    ((single  3.5)
     (double  16777217)
     (integer 9007199254740993))
    |}];
  require_does_raise (fun () -> F64.box (Value.to_f64_exn single));
  [%expect
    {|
    ("Value.to_typed_tensor_exn: type mismatch"
      (expected Float)
      (actual   Float32))
    |}]
;;

let%expect_test "bfloat16 host storage uses two bytes and PJRT preserves every bit" =
  let bits = [ 0; 0x8000; 0x3f80; 0x7fc1; 0x7f80; 0xffff ] in
  let t = T.of_list Bfloat16 (List.map bits ~f:Bfloat16.of_bits_exn) in
  let storage = Tensor.Private.to_bfloat16_bigarray t in
  print_s [%message "" ~bytes:(Bigarray.Genarray.size_in_bytes storage : int)];
  [%expect {| (bytes 12) |}];
  let device = Fox_jit.device_put (Value.of_typed_tensor t) in
  Exn.protect
    ~finally:(fun () -> Fox_jit.release device)
    ~f:(fun () ->
      let result = Value.to_typed_tensor_exn Bfloat16 device in
      let payloads =
        List.mapi bits ~f:(fun i _ ->
          sprintf "%04x" (Bfloat16.to_bits (T.get result [: i :])))
      in
      print_s [%sexp (payloads : string list)]);
  [%expect {| (0000 8000 3f80 7fc1 7f80 ffff) |}]
;;

let%expect_test "the JIT emits a Bfloat16 dot with Float32 output and no widening" =
  let%fox square (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
    Value.matmul ~out_type:(T Float32) ~precision:`High x x
  in
  let run = Fox.jit ~result:`Host ~print_hlo:true square in
  let x = T.create Bfloat16 ~dims:[: 2; 2 :] (Bfloat16.of_float 1.) in
  let output = run (Value.of_typed_tensor x) in
  String.split_lines [%expect.output]
  |> List.filter ~f:(fun line ->
    List.exists [ " parameter("; " convert("; " dot(" ] ~f:(fun substring ->
      String.is_substring line ~substring))
  |> List.iter ~f:print_endline;
  print_s [%sexp (Value.type_ output : Type.Packed.t)];
  [%expect
    {|
      v_0.1 = bf16[2,2]{1,0} parameter(0)
      dot.1 = f32[2,2]{1,0} dot(v_0.1, v_0.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={high,high}
    Float32
    |}]
;;

let%expect_test "Bfloat16 conversion handles ties, subnormals, overflow, signed zero and \
                 NaNs"
  =
  List.iter
    [ 0x3f80_8000l
    ; 0xbf81_8000l
    ; 0x0000_8001l
    ; 0x007f_8000l
    ; 0x7f7f_8000l
    ; 0xff7f_8000l
    ; 0x8000_0000l
    ; 0x7f80_0001l
    ; 0x7fff_ffffl
    ]
    ~f:(fun bits ->
      let x = Float32.of_bits bits |> Bfloat16.of_float32 in
      printf "%08lx -> %04x\n" bits (Bfloat16.to_bits x));
  [%expect
    {|
    3f808000 -> 3f80
    bf818000 -> bf82
    00008001 -> 0001
    007f8000 -> 0080
    7f7f8000 -> 7f80
    ff7f8000 -> ff80
    80000000 -> 8000
    7f800001 -> 7fc0
    7fffffff -> 7fff
    |}];
  require_does_raise (fun () -> Bfloat16.of_bits_exn (-1));
  [%expect {| (Invalid_argument "Bfloat16.of_bits_exn: expected 16 bits") |}];
  require_does_raise (fun () -> Bfloat16.of_bits_exn 0x1_0000);
  [%expect {| (Invalid_argument "Bfloat16.of_bits_exn: expected 16 bits") |}]
;;

let%expect_test "Bfloat16 comparison and hashing agree across signed zeroes and NaN \
                 payloads"
  =
  let check a b =
    print_s
      [%message
        (a : Bfloat16.t)
          (b : Bfloat16.t)
          ~equal:(Bfloat16.equal a b : bool)
          ~compare:(Bfloat16.compare a b : int)
          ~same_hash:(Bfloat16.hash a = Bfloat16.hash b : bool)]
  in
  check (Bfloat16.of_float 0.) (Bfloat16.of_float (-0.));
  [%expect
    {|
    ((a         0)
     (b         -0)
     (equal     true)
     (compare   0)
     (same_hash true))
    |}];
  check (Bfloat16.of_bits_exn 0x7fc1) (Bfloat16.of_bits_exn 0x7fff);
  [%expect
    {|
    ((a         NAN)
     (b         NAN)
     (equal     true)
     (compare   0)
     (same_hash true))
    |}];
  let x = Bfloat16.of_float (-1.5) in
  print_s
    [%message "" ~less_than_one:(Bfloat16.compare x (Bfloat16.of_float 1.) < 0 : bool)];
  [%expect {| (less_than_one true) |}];
  check x (Bfloat16.t_of_sexp (Bfloat16.sexp_of_t x));
  [%expect
    {|
    ((a         -1.5)
     (b         -1.5)
     (equal     true)
     (compare   0)
     (same_hash true))
    |}]
;;
