open! Core
open! Ox
open! Fox_core

(* Validation rows contain [time] inputs and one lookahead token. Build another row ending
   at the midpoint of each ordinary row. Never take the previous row's lookahead as an
   extra input. *)
let shift ~copy_rows ~previous windows =
  let batch, time =
    match Tensor.Typed.dims windows with
    | [: batch; width :] when batch > 0 && width > 1 && width % 2 = 1 -> batch, width - 1
    | _ -> invalid_arg "Expected an even context and one lookahead token"
  in
  Copy_head.check_groups ~rows:copy_rows ~batch ~groups:1;
  let half = time / 2 in
  let get x row col = Tensor.Typed.I64.get x [: row; col :] in
  Tensor.Typed.I64.init_rows ~rows:batch ~columns:(time + 1) ~f:(fun ~row ~column ->
    match row, previous with
    | _, None when row < copy_rows -> get windows row column
    | _ when column >= half -> get windows row (column - half)
    | 0, Some prev -> get prev (batch - 1) (half + column)
    | _ -> get windows (row - 1) (half + column))
;;

(* The first copy window has no preceding context. Use all of its ordinary scores. *)
let mean ~initial_rows ~ordinary ~shifted =
  let get scores ~row ~half =
    Tensor.Typed.F32.get scores [: row; half :] |> F32.box |> Float32.to_float
  in
  let batch = (Tensor.Typed.dims ordinary).:(0) in
  let total = ref 0. in
  for row = 0 to batch - 1 do
    let left =
      if row < initial_rows then get ordinary ~row ~half:0 else get shifted ~row ~half:1
    in
    total := !total +. left +. get ordinary ~row ~half:1
  done;
  !total /. Float.of_int (2 * batch)
;;

let%expect_test "The second half predicts the next targets even across batches" =
  let chunk ?(rows = 2) offset =
    Tensor.Typed.I64.init_rows ~rows ~columns:5 ~f:(fun ~row ~column ->
      I64.of_int (offset + (4 * row) + column))
  in
  let show x =
    let rows =
      List.init
        (Tensor.Typed.dims x).:(0)
        ~f:(fun row ->
          List.init 5 ~f:(fun column ->
            Tensor.Typed.I64.get x [: row; column :] |> I64.to_int_trunc))
    in
    print_s [%sexp (rows : int list list)]
  in
  let first = chunk 0 in
  show (shift ~copy_rows:1 ~previous:None first);
  [%expect {| ((0 1 2 3 4) (2 3 4 5 6)) |}];
  show (shift ~copy_rows:2 ~previous:None (chunk ~rows:4 0));
  [%expect {| ((0 1 2 3 4) (4 5 6 7 8) (6 7 8 9 10) (10 11 12 13 14)) |}];
  show (shift ~copy_rows:2 ~previous:(Some first) (chunk 8));
  [%expect {| ((6 7 8 9 10) (10 11 12 13 14)) |}]
;;

let%expect_test "Keep the first complete copy window in the original layout" =
  let ordinary = Tensor.Typed.of_list2_exn Float32 [ [ 1.s; 2.s ]; [ 3.s; 4.s ] ] in
  let shifted = Tensor.Typed.of_list2_exn Float32 [ [ 50.s; 5.s ]; [ 60.s; 7.s ] ] in
  print_s [%sexp (mean ~initial_rows:1 ~ordinary ~shifted : float)];
  [%expect {| 3.5 |}];
  print_s [%sexp (mean ~initial_rows:0 ~ordinary ~shifted : float)];
  [%expect {| 4.5 |}];
  print_s [%sexp (mean ~initial_rows:2 ~ordinary ~shifted : float)];
  [%expect {| 2.5 |}]
;;
