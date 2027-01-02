open! Base
open Stdlib.Bigarray
open Openxla

let vector kind values = genarray_of_array1 (Array1.of_array kind c_layout values)

let reject f =
  match f () with
  | _ -> failwith "Expected invalid indexing operation to fail"
  | exception (Invalid_argument _ | Error _) -> ()
;;

let run client =
  let builder = Builder.create "indexing" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [| 2; 3; 4 |]) in
  let indices = Op.parameter builder ~index:1 (Shape.create S32 [| 4 |]) in
  let columns = Op.constant builder (vector int64 [| 3L; 1L |]) in
  let none = Op.constant builder (vector int32 [||]) in
  let starts = [| 0; 1; 0 |]
  and limits = [| 2; 3; 4 |] in
  let block = Op.slice x ~starts ~limits in
  let strided = Op.slice x ~starts ~limits ~strides:[| 1; 2; 3 |] in
  let empty = Op.slice x ~starts ~limits:[| 2; 1; 4 |] in
  let rows = Op.index_select x ~axis:(-2) ~indices in
  let cols = Op.index_select x ~axis:2 ~indices:columns in
  let no_rows = Op.index_select empty ~axis:1 ~indices:none in
  let no_batches = Op.index_select x ~axis:0 ~indices:none in
  let joined = Op.concatenate [| block; empty; rows |] ~axis:(-2) in
  let added_rows = Op.index_add x ~axis:1 ~indices ~updates:rows in
  let added_cols = Op.index_add x ~axis:(-1) ~indices:columns ~updates:cols in
  let unchanged = Op.index_add x ~axis:0 ~indices:none ~updates:no_batches in
  let still_empty = Op.index_add empty ~axis:1 ~indices:none ~updates:empty in
  reject (fun () -> Op.slice x ~starts:[| 0 |] ~limits);
  reject (fun () -> Op.slice x ~starts ~limits:[| 2; 3 |]);
  reject (fun () -> Op.slice x ~starts ~limits ~strides:[| 1 |]);
  reject (fun () -> Op.slice x ~starts ~limits ~strides:[| 1; 0; 1 |]);
  reject (fun () -> Op.slice x ~starts:[| 0; -1; 0 |] ~limits);
  reject (fun () -> Op.slice x ~starts ~limits:[| 2; 0; 4 |]);
  reject (fun () -> Op.slice x ~starts ~limits:[| 2; 3; 5 |]);
  reject (fun () -> Op.index_select x ~axis:3 ~indices);
  reject (fun () -> Op.index_select x ~axis:(-4) ~indices);
  reject (fun () -> Op.index_select empty ~axis:1 ~indices);
  reject (fun () -> Op.index_select x ~axis:0 ~indices:(Op.scalar_s32 builder #0l));
  reject (fun () -> Op.index_select x ~axis:0 ~indices:(Op.convert indices F32));
  let other = Op.constant (Builder.create "other") (vector int32 [| 1l |]) in
  reject (fun () -> Op.index_select x ~axis:0 ~indices:other);
  reject (fun () -> Op.concatenate [||] ~axis:0);
  reject (fun () -> Op.concatenate [| x |] ~axis:3);
  reject (fun () -> Op.concatenate [| x; block |] ~axis:0);
  reject (fun () -> Op.concatenate [| x; indices |] ~axis:0);
  reject (fun () -> Op.concatenate [| indices; columns |] ~axis:0);
  reject (fun () -> Op.concatenate [| indices; other |] ~axis:0);
  reject (fun () -> Op.index_add x ~axis:1 ~indices ~updates:x);
  reject (fun () -> Op.index_add x ~axis:1 ~indices ~updates:(Op.convert rows F64));
  reject (fun () ->
    Op.index_add
      x
      ~axis:0
      ~indices:other
      ~updates:(Op.slice x ~starts:[| 0; 0; 0 |] ~limits:[| 1; 3; 4 |]));
  let program =
    Computation.tuple
      [| block
       ; strided
       ; rows
       ; cols
       ; no_rows
       ; no_batches
       ; joined
       ; added_rows
       ; added_cols
       ; unchanged
       ; still_empty
      |]
  in
  let data =
    Array3.init float32 c_layout 2 3 4 (fun i j k ->
      Int.to_float ((100 * i) + (10 * j) + k))
  in
  let results =
    Executable.run
      (Executable.compile client program)
      [| Buffer.of_bigarray client (genarray_of_array3 data)
       ; Buffer.of_bigarray client (vector int32 [| 1l; -1l; 1l; 99l |])
      |]
  in
  let check index a b c expected =
    [%test_eq: int array] (Shape.dims (Buffer.shape results.(index))) [| a; b; c |];
    let values = array3_of_genarray (Buffer.to_bigarray results.(index) ~kind:float32) in
    for i = 0 to a - 1 do
      for j = 0 to b - 1 do
        for k = 0 to c - 1 do
          assert (Float.(values.{i, j, k} = expected i j k))
        done
      done
    done
  in
  check 0 2 2 4 (fun i j k -> data.{i, j + 1, k});
  check 1 2 1 2 (fun i _ k -> data.{i, 1, 3 * k});
  check 2 2 4 4 (fun i j k -> data.{i, [| 1; 0; 1; 2 |].(j), k});
  check 3 2 3 2 (fun i j k -> data.{i, j, [| 3; 1 |].(k)});
  [%test_eq: int array] (Shape.dims (Buffer.shape results.(4))) [| 2; 0; 4 |];
  [%test_eq: int array] (Shape.dims (Buffer.shape results.(5))) [| 0; 3; 4 |];
  check 6 2 6 4 (fun i j k -> data.{i, [| 1; 2; 1; 0; 1; 2 |].(j), k});
  (* The two out-of-range indices are dropped. Row 1 receives two updates. *)
  check 7 2 3 4 (fun i j k -> data.{i, j, k} *. if j = 1 then 3. else 1.);
  check 8 2 3 4 (fun i j k -> data.{i, j, k} *. if k = 1 || k = 3 then 2. else 1.);
  check 9 2 3 4 (fun i j k -> data.{i, j, k});
  [%test_eq: int array] (Shape.dims (Buffer.shape results.(10))) [| 2; 0; 4 |]
;;

let dynamic_update client =
  let builder = Builder.create "dynamic_update" in
  let row = Op.parameter builder ~index:0 (Shape.create_iarray S64 [::]) in
  let col = Op.scalar_s64 builder #1L in
  let matrix kind data =
    Op.constant builder (genarray_of_array2 (Array2.of_array kind c_layout data))
  in
  let x = matrix float32 [| [| 1.; 2.; 3. |]; [| 4.; 5.; 6. |] |] in
  let numbers = matrix float32 [| [| -0.; 8. |] |] in
  let mask =
    matrix char [| [| '\001'; '\000'; '\000' |]; [| '\000'; '\001'; '\000' |] |]
  in
  let booleans = matrix char [| [| '\000'; '\001' |] |] in
  let write operand update =
    Op.dynamic_update_slice operand ~update ~starts:(stack_ [: row; col :]) [@nontail]
  in
  reject (fun () -> Op.dynamic_update_slice x ~update:numbers ~starts:[: row :]);
  reject (fun () -> write x booleans);
  reject (fun () -> write x row);
  reject (fun () -> write numbers x);
  let bad start =
    reject (fun () -> Op.dynamic_update_slice x ~update:numbers ~starts:[: row; start :])
  in
  bad (Op.scalar_s32 builder #0l);
  bad (Op.scalar_f32 builder #0.s);
  bad (Op.constant builder (vector int64 [| 0L |]));
  bad (Op.scalar_s64 (Builder.create "other") #0L);
  let outputs = Computation.tuple_iarray [: write x numbers; write mask booleans :] in
  let executable = Executable.compile client outputs in
  let check start row =
    let input = genarray_of_array0 (Array0.of_value int64 c_layout start) in
    let out = Executable.run executable [| Buffer.of_bigarray client input |] in
    let data = Buffer.to_bigarray out.(0) ~kind:float32 |> array2_of_genarray in
    let bits = Buffer.to_bigarray out.(1) ~kind:char |> array2_of_genarray in
    [%test_eq: int64] (Stdlib.Int64.bits_of_float data.{row, 1}) Int64.min_value;
    [%test_eq: float] data.{row, 2} 8.;
    [%test_eq: char] bits.{row, 1} '\000';
    [%test_eq: char] bits.{row, 2} '\001';
    [%test_eq: char] bits.{1 - row, 2} '\000';
    [%test_eq: float] data.{1 - row, 2} (if row = 0 then 6. else 3.)
  in
  check (-3L) 0;
  check 1L 1;
  check 12L 1
;;

let sorting client =
  let builder = Builder.create "stable_permutations" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray F32 [: 8 :]) in
  let integers = Op.parameter builder ~index:1 (Shape.create_iarray S64 [: 4 :]) in
  let rows = Op.iota builder ~axis:(-2) (Shape.create_iarray S32 [: 3; 2 :]) in
  let empty = Op.iota builder ~axis:0 (Shape.create_iarray F64 [: 0; 3 :]) in
  let asc op = Op.argsort op ~axis:(-1) ~descending:false in
  let desc op = Op.argsort op ~axis:0 ~descending:true in
  reject (fun () -> Op.iota builder ~axis:0 (Shape.create_iarray Pred [: 1 :]));
  reject (fun () -> Op.iota builder ~axis:0 (Shape.create_iarray S64 [::]));
  reject (fun () -> Op.argsort input ~axis:1 ~descending:false);
  reject (fun () -> asc (Op.eq input input));
  let program =
    Computation.tuple_iarray
      [: asc input
       ; desc input
       ; asc (Op.convert input BF16)
       ; desc (Op.convert input F64)
       ; desc integers
       ; rows
       ; desc rows
       ; desc empty
      :]
  in
  let hlo = Computation.to_hlo_text program in
  List.iter [ " sort("; "is_stable=true"; " iota(" ] ~f:(fun substring ->
    if not (String.is_substring hlo ~substring) then failwith hlo);
  let executable = Executable.compile client program in
  Buffer.with_scope (fun scope ->
    let data =
      vector
        float32
        [| Float.nan; 3.; -0.; 0.; Float.neg_infinity; Float.infinity; -.Float.nan; 3. |]
    in
    let integers =
      vector int64 [| Int64.min_value; Int64.max_value; 0L; Int64.max_value |]
    in
    let x = Buffer.of_bigarray_in scope client data in
    let y = Buffer.of_bigarray_in scope client integers in
    let results = Executable.run_in scope executable (stack_ [: x; y :]) in
    let check (buffer @ local) expected =
      let data = Buffer.to_bigarray buffer ~kind:int64 in
      let flat = reshape_1 data (Array.length expected) in
      [%test_eq: int64 array] (Array.init (Array1.dim flat) ~f:(Array1.get flat)) expected
    in
    let ascending = [| 4L; 2L; 3L; 1L; 7L; 5L; 0L; 6L |] in
    let descending = [| 0L; 6L; 5L; 1L; 7L; 2L; 3L; 4L |] in
    check results.:(0) ascending;
    check results.:(1) descending;
    check results.:(2) ascending;
    check results.:(3) descending;
    check results.:(4) [| 1L; 3L; 2L; 0L |];
    let rows = Buffer.to_bigarray results.:(5) ~kind:int32 |> array2_of_genarray in
    for i = 0 to 2 do
      for j = 0 to 1 do
        [%test_eq: int32] rows.{i, j} (Int32.of_int_exn i)
      done
    done;
    check results.:(6) [| 2L; 2L; 1L; 1L; 0L; 0L |];
    [%test_eq: int iarray] (Shape.dims_iarray (Buffer.shape results.:(7))) [: 0; 3 :])
;;
