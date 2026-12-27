open! Core
open! Ox_kernel
open! Fox_core
module T = Tensor.Typed

let%test_unit "boxed and unboxed access share storage at every rank" =
  let x = Float32.one_ulp `Up 1.0s in
  for rank = 0 to 5 do
    let dims = Iarray.init rank ~f:(fun i -> i + 1) in
    let last = Iarray.map dims ~f:Int.pred in
    let t : float32 T.t = T.F32.create ~dims #1.0s in
    T.F32.set t last (F32.unbox x);
    [%test_eq: Float32.t] (T.get t last) x;
    T.set t last 2.0s;
    let y : f32 = T.F32.get t last in
    [%test_eq: Float32.t] (F32.box y) 2.0s;
    T.F32.fill t #3.0s;
    T.iter t ~f:(fun z -> [%test_eq: Float32.t] z 3.0s)
  done
;;

let%test_unit "native indexing accepts stack-allocated indices" =
  let[@zero_alloc] update t i j =
    let index = stack_ [: i; j :] in
    T.I64.set t index (I64.succ (T.I64.get t index)) [@nontail]
  in
  let t = T.I64.create ~dims:[: 2; 3 :] #0L in
  update t 1 2;
  [%test_eq: int64] (T.get t [: 1; 2 :]) 1L
;;

let%test_unit "unboxed scalars retain precision across a Value round trip" =
  let f32 : f32 = #16_777_216.s in
  let f64 : f64 = #16_777_217. in
  let i64 : i64 = #9_007_199_254_740_993L in
  let round_trip t = Value.of_typed_tensor t |> Value.to_typed_tensor_exn (T.type_ t) in
  let x : f32 = T.F32.of_lit f32 |> round_trip |> T.F32.item in
  let y : f64 = T.F64.of_lit f64 |> round_trip |> T.F64.item in
  let z : i64 = T.I64.of_lit i64 |> round_trip |> T.I64.item in
  [%test_eq: Float32.t] (F32.box x) 16_777_216.0s;
  [%test_eq: float] (F64.box y) 16_777_217.;
  [%test_eq: int64] (I64.box z) 9_007_199_254_740_993L
;;

let%test_unit "unboxed iarrays are copied in row-major order" =
  let v : i64 iarray = [: I64.min_value; #9_007_199_254_740_993L; I64.max_value :] in
  let t = T.I64.of_iarray v in
  let snapshot : i64 iarray = T.I64.to_iarray t in
  T.I64.fill t #0L;
  for i = 0 to Iarray.length v - 1 do
    [%test_eq: int64] (I64.box snapshot.:(i)) (I64.box v.:(i));
    [%test_eq: int64] (T.get t [: i :]) 0L
  done;
  let t =
    T.F64.init ~dims:[: 2; 3 :] ~f:(fun index ->
      F64.of_int ((10 * index.:(0)) + index.:(1)))
  in
  let row = T.left_slice t ~indices:[: 1 :] in
  let part = T.sub_left t ~pos:1 ~len:1 in
  T.F64.set row [: 1 :] #4.5;
  [%test_eq: float] (F64.box (T.F64.get part [: 0; 1 :])) 4.5;
  [%test_eq: float] (T.get t [: 1; 1 :]) 4.5;
  let flat : f64 iarray = T.F64.to_iarray t in
  [%test_eq: float list]
    (List.init (Iarray.length flat) ~f:(fun i -> F64.box flat.:(i)))
    [ 0.; 1.; 2.; 10.; 4.5; 12. ]
;;

let%test_unit "unboxed maps and indexed iteration preserve shape and visit each element" =
  let module U = T.F32 in
  let a = U.of_iarray [: #2.s; #4.s :] in
  let b = U.map a ~f:(fun x -> F32.mul x #3.s) in
  let c = U.map2 a b ~f:F32.add in
  let d = U.mapi c ~f:(fun i x -> F32.add x (F32.of_int i.:(0))) in
  let indices = ref [] in
  U.iteri d ~f:(fun i x ->
    indices := i :: !indices;
    [%test_eq: Float32.t] (F32.box x) (T.get d i));
  [%test_eq: int iarray list] (List.rev !indices) [ [: 0 :]; [: 1 :] ];
  let flat : f32 iarray = U.to_iarray d in
  [%test_eq: Float32.t] (F32.box flat.:(0)) 8.0s;
  [%test_eq: Float32.t] (F32.box flat.:(1)) 17.0s;
  let matrix = U.create ~dims:[: 1; 2 :] #0.s in
  assert (Exn.does_raise (fun () -> U.map2 a matrix ~f:F32.add))
;;

let%test_unit "empty tensors skip callbacks and fail invalid accesses" =
  let module U = T.I64 in
  let dims = [: 2; 0; 3 :] in
  let t = U.init ~dims ~f:(fun _ -> assert false) in
  [%test_eq: int iarray] (T.dims t) dims;
  U.iter t ~f:(fun _ -> assert false);
  U.iteri t ~f:(fun _ _ -> assert false);
  [%test_eq: int] (Iarray.length (U.to_iarray t)) 0;
  assert (Exn.does_raise (fun () -> I64.box (U.get t [: 0; 0; 0 :])));
  let t = U.create ~dims:[: 2; 2 :] #0L in
  assert (Exn.does_raise (fun () -> I64.box (U.item t)));
  (* These row and column indices would alias valid elements if we only checked the
     flattened offset. *)
  List.iter
    [ [: 0; 2 :]; [: 1; -1 :]; [: 0 :]; [: 0; 0; 0 :] ]
    ~f:(fun index ->
      assert (Exn.does_raise (fun () -> I64.box (U.get t index)));
      assert (Exn.does_raise (fun () -> U.set t index #1L)))
;;

let%test_unit "unboxed constants and results retain their precision across jit" =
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
  [%test_eq: Float32.t] (F32.box (Value.to_f32_exn single)) 3.5s;
  [%test_eq: float] (F64.box (Value.to_f64_exn double)) 16_777_217.;
  [%test_eq: int64] (I64.box (Value.to_i64_exn integer)) 9_007_199_254_740_993L;
  assert (Exn.does_raise (fun () -> F64.box (Value.to_f64_exn single)))
;;

let%test_unit "bfloat16 host storage uses two bytes and PJRT preserves every bit" =
  let bits = [ 0; 0x8000; 0x3f80; 0x7fc1; 0x7f80; 0xffff ] in
  let t = T.of_list Bfloat16 (List.map bits ~f:Bfloat16.of_bits_exn) in
  let storage = Tensor.Private.to_bfloat16_bigarray t in
  [%test_eq: int] (Bigarray.Genarray.size_in_bytes storage) (2 * List.length bits);
  let device = Fox_jit.device_put (Value.of_typed_tensor t) in
  Exn.protect
    ~finally:(fun () -> Fox_jit.release device)
    ~f:(fun () ->
      let result = Value.to_typed_tensor_exn Bfloat16 device in
      List.iteri bits ~f:(fun i bits ->
        [%test_eq: int] (Bfloat16.to_bits (T.get result [: i :])) bits))
;;

let%expect_test "the JIT emits a Bfloat16 dot with Float32 output and no widening" =
  let%fox square (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
    Value.matmul_bf16 ~precision:`High x x
  in
  let run = Fox.jit ~result:`Host ~print_hlo:true square in
  let x = T.create Bfloat16 ~dims:[: 2; 2 :] (Bfloat16.of_float 1.) in
  let output = run (Value.of_typed_tensor x) in
  let hlo = [%expect.output] in
  let dot =
    String.split_lines hlo |> List.find_exn ~f:(String.is_substring ~substring:" dot(")
  in
  assert (String.is_substring hlo ~substring:"bf16[2,2]");
  assert (String.is_substring dot ~substring:"f32[2,2]");
  assert (String.is_substring dot ~substring:"operand_precision={high,high}");
  assert (not (String.is_substring hlo ~substring:"convert("));
  print_s [%sexp (Value.type_ output : Type.Packed.t)];
  [%expect {| Float32 |}]
;;
