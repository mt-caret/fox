open! Base
open Stdlib.Bigarray
open Openxla

let reject f =
  match f () with
  | _ -> failwith "Expected invalid metadata"
  | exception Invalid_argument _ -> ()
;;

(* Exercise the allocation guarantee across the library interface. *)
let[@zero_alloc] check_shape s =
  match Shape.element_type s with
  | F32 ->
    Shape.rank s = 2
    && Shape.num_elements s = 6
    && Shape.dim s 0 = 2
    && (Shape.dims_iarray s).:(1) = 3
  | F16 | BF16 | F64 | Pred | S8 | U8 | S16 | U16 | S32 | S64 -> false
;;

let borrowed_constant builder (array @ local) = Op.constant builder array

let run client =
  let dims = [: 2; 3 :] in
  let shape = Shape.create_iarray F32 dims in
  assert (check_shape shape);
  assert (phys_equal (Shape.dims_iarray shape) dims);
  let copy = Shape.dims shape in
  copy.(0) <- 0;
  assert (check_shape shape);
  reject (fun () -> Shape.dim shape (-1));
  reject (fun () -> Shape.dim shape 2);
  assert (Shape.num_elements (Shape.create_iarray F64 [::]) = 1);
  assert (Shape.num_elements (Shape.create_iarray F64 [: Int.max_value; 2; 0 :]) = 0);
  reject (fun () -> Shape.create_iarray F32 [: 0; -1 :]);
  reject (fun () -> Shape.create_iarray F32 [: Int.max_value; 2 :]);
  reject (fun () -> Shape.create_iarray F32 [: Int.max_value :]);
  reject (fun () -> Shape.create_iarray F32 (Iarray.init 17 ~f:(fun _ -> 1)));
  let builder = Builder.create "immutable_metadata" in
  let x = Op.parameter builder ~index:0 shape in
  assert (check_shape (Op.shape x));
  reject (fun () -> Op.transpose_iarray x [: 1; 1 :]);
  reject (fun () -> Op.reduce_sum_iarray x ~axes:[: 1; -1 :]);
  reject (fun () -> Op.broadcast_in_dim_iarray x ~dims:[: 3; 2 :] ~axes:[: 1; 0 :]);
  let y = Op.transpose_iarray x (stack_ [: 1; 0 :]) in
  let y =
    Op.slice_iarray
      y
      ~starts:(stack_ [: 0; 0 :])
      ~limits:(stack_ [: 3; 2 :])
      ~strides:(stack_ [: 2; 1 :])
  in
  let y = Op.reshape_iarray y (stack_ [: 4 :]) in
  let y = Op.broadcast_in_dim_iarray y ~dims:(stack_ [: 2; 4 :]) ~axes:(stack_ [: 1 :]) in
  let sums = Op.reduce_sum_iarray ~keep_dims:true y ~axes:(stack_ [: -1 :]) in
  let data =
    genarray_of_array2
      (Array2.of_array float32 c_layout [| [| 1.; 2.; 3. |]; [| 4.; 5.; 6. |] |])
  in
  let constant = borrowed_constant builder data in
  reject (fun () -> Op.concatenate_iarray [::] ~axis:0);
  reject (fun () -> Op.concatenate_iarray [: sums; x :] ~axis:0);
  reject (fun () -> Computation.tuple_iarray [::]);
  let joined = Op.concatenate_iarray (stack_ [: sums; x :]) ~axis:(-1) in
  let program = Computation.tuple_iarray (stack_ [: sums; constant; joined :]) in
  let input = Buffer.of_bigarray client data in
  Genarray.fill data 0.;
  let results = Executable.run (Executable.compile client program) [| input |] in
  let sums = array2_of_genarray (Buffer.to_bigarray results.(0) ~kind:float32) in
  [%test_eq: int iarray] (Shape.dims_iarray (Buffer.shape results.(0))) [: 2; 1 :];
  assert (Float.(sums.{0, 0} = 14. && sums.{1, 0} = 14.));
  assert (check_shape (Buffer.shape results.(1)));
  let copy = array2_of_genarray (Buffer.to_bigarray results.(1) ~kind:float32) in
  assert (Float.(copy.{0, 0} = 1. && copy.{1, 2} = 6.));
  [%test_eq: int iarray] (Shape.dims_iarray (Buffer.shape results.(2))) [: 2; 4 :];
  let joined = array2_of_genarray (Buffer.to_bigarray results.(2) ~kind:float32) in
  for i = 0 to 1 do
    [%test_eq: float] joined.{i, 0} sums.{i, 0};
    for j = 0 to 2 do
      [%test_eq: float] joined.{i, j + 1} copy.{i, j}
    done
  done
;;
