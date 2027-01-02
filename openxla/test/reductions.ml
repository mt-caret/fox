open! Base
open Stdlib.Bigarray
open Openxla

let reject f =
  match f () with
  | _ -> failwith "Expected an invalid reduction to fail"
  | exception Invalid_argument _ -> ()
;;

let check : type a b. Buffer.t -> (a, b) kind -> int array -> a array -> unit =
  fun buffer kind dims expected ->
  let data = Buffer.to_bigarray buffer ~kind in
  [%test_eq: int array] (Genarray.dims data) dims;
  let values = reshape_1 data (Array.length expected) in
  let show (x : a) =
    match kind with
    | Float32 -> Float.to_string x
    | Float16 -> Float.to_string x
    | Int32 -> Int32.to_string x
    | Char -> Int.to_string (Char.to_int x)
    | _ -> assert false
  in
  Array.iteri expected ~f:(fun i v ->
    let actual = values.{i} in
    if Poly.(actual <> v)
    then
      failwith
        [%string
          "%{Buffer.shape buffer#Shape} element %{i#Int} expected %{show v}, got %{show \
           actual}"])
;;

let close a b =
  if not Float.(abs (a -. b) < 1e-5)
  then failwith [%string "Expected %{b#Float}, got %{a#Float}"]
;;

let run client =
  let builder = Builder.create "reductions" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| 2; 3 |]) in
  let positive = Op.gt x (Op.zeros_like x) in
  let integers = Op.convert x S32 in
  let empty = Op.slice x ~starts:[| 0; 0 |] ~limits:[| 2; 0 |] in
  let empty_pred = Op.convert empty Pred in
  let axes = [| -1 |] in
  reject (fun () -> Op.reduce_min positive ~axes);
  reject (fun () -> Op.reduce_mean integers ~axes);
  reject (fun () -> Op.reduce_any x ~axes);
  reject (fun () -> Op.reduce_prod x ~axes:[| 1; -1 |]);
  reject (fun () -> Op.reduce_all positive ~axes:[| -3 |]);
  reject (fun () -> Op.softmax integers);
  reject (fun () -> Op.log_softmax ~axis:2 x);
  let program =
    Computation.tuple
      [| Op.reduce_min x ~axes
       ; Op.reduce_max x ~axes:[| 0 |] ~keep_dims:true
       ; Op.reduce_prod integers ~axes
       ; Op.reduce_mean x ~axes:[| -1; 0 |] ~keep_dims:true
       ; Op.reduce_all positive ~axes
       ; Op.reduce_any positive ~axes:[| 0 |]
       ; Op.reduce_prod empty ~axes
       ; Op.reduce_min empty ~axes
       ; Op.reduce_max empty ~axes
       ; Op.reduce_all empty_pred ~axes
       ; Op.reduce_any empty_pred ~axes
       ; Op.reduce_mean empty ~axes
       ; Op.reduce_sum x ~axes:[||]
      |]
  in
  let data =
    Array2.of_array float32 c_layout [| [| -3.; -2.; -1. |]; [| 4.; 5.; 6. |] |]
  in
  let results =
    Executable.run
      (Executable.compile client program)
      [| Buffer.of_bigarray client (genarray_of_array2 data) |]
  in
  check results.(0) float32 [| 2 |] [| -3.; 4. |];
  check results.(1) float32 [| 1; 3 |] [| 4.; 5.; 6. |];
  check results.(2) int32 [| 2 |] [| -6l; 120l |];
  check results.(3) float32 [| 1; 1 |] [| 1.5 |];
  check results.(4) char [| 2 |] [| '\000'; '\001' |];
  check results.(5) char [| 3 |] [| '\001'; '\001'; '\001' |];
  check results.(6) float32 [| 2 |] [| 1.; 1. |];
  check results.(7) float32 [| 2 |] [| Float.infinity; Float.infinity |];
  check results.(8) float32 [| 2 |] [| Float.neg_infinity; Float.neg_infinity |];
  check results.(9) char [| 2 |] [| '\001'; '\001' |];
  check results.(10) char [| 2 |] [| '\000'; '\000' |];
  let means = array1_of_genarray (Buffer.to_bigarray results.(11) ~kind:float32) in
  assert (Float.is_nan means.{0} && Float.is_nan means.{1});
  check results.(12) float32 [| 2; 3 |] [| -3.; -2.; -1.; 4.; 5.; 6. |];
  let builder = Builder.create "normalization" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| 2; 2 |]) in
  let fp16 = Op.parameter builder ~index:1 (Shape.create F16 [| 2; 2 |]) in
  let bf16 = Op.parameter builder ~index:2 (Shape.create BF16 [| 2; 2 |]) in
  let program =
    Computation.tuple
      [| Op.softmax x
       ; Op.log_softmax ~axis:0 x
       ; Op.reduce_mean fp16 ~axes
       ; Op.softmax bf16
      |]
  in
  let data = [| [| 40000.; 40000. |]; [| 1000.; 1001. |] |] in
  let input kind =
    Buffer.of_bigarray client (genarray_of_array2 (Array2.of_array kind c_layout data))
  in
  (* Actual BF16 inputs avoid relying on rounding across fused conversions. *)
  let bits =
    Array2.of_array
      int16_unsigned
      c_layout
      [| [| 0x447a; 0x447a |]; [| 0x447a; 0xc47a |] |]
  in
  let results =
    Executable.run
      (Executable.compile client program)
      [| input float32
       ; input float16
       ; Buffer.of_bf16_bits client (genarray_of_array2 bits)
      |]
  in
  let matrix i = array2_of_genarray (Buffer.to_bigarray results.(i) ~kind:float32) in
  let probs = matrix 0
  and logs = matrix 1 in
  close probs.{0, 0} 0.5;
  close probs.{1, 0} (1. /. (1. +. Float.exp 1.));
  close probs.{1, 1} (1. -. probs.{1, 0});
  close logs.{0, 1} 0.;
  close logs.{1, 0} (-39000.);
  close logs.{1, 1} (-38999.);
  (* The first row overflows if the sum is accumulated in F16. *)
  check results.(2) float16 [| 2 |] [| 40000.; 1000.5 |];
  let probs = array2_of_genarray (Buffer.to_bf16_bits results.(3)) in
  assert (probs.{0, 0} = 0x3f00 && probs.{0, 1} = 0x3f00);
  assert (probs.{1, 0} = 0x3f80 && probs.{1, 1} = 0)
;;
