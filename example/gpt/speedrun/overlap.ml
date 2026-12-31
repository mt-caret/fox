open! Core
open! Ox
open! Fox_core

(* Validation rows contain [time] inputs and one lookahead token. Build another row ending
   at the midpoint of each ordinary row. Never take the previous row's lookahead as an
   extra input. *)
let shift ~previous windows =
  let batch, time =
    match Tensor.Typed.dims windows with
    | [: batch; width :] when batch > 0 && width > 1 && width % 2 = 1 -> batch, width - 1
    | _ -> invalid_arg "Expected an even context and one lookahead token"
  in
  let half = time / 2 in
  let get x row col = Tensor.Typed.I64.get x [: row; col :] in
  Tensor.Typed.I64.init_rows ~rows:batch ~columns:(time + 1) ~f:(fun ~row ~column ->
    match row, previous with
    | 0, None -> get windows 0 column
    | _ when column >= half -> get windows row (column - half)
    | 0, Some prev -> get prev (batch - 1) (half + column)
    | _ -> get windows (row - 1) (half + column))
;;

(* Use the first row in full. For every later row, use the new window's second half in
   place of the ordinary window's first half. *)
let mean ~first ~ordinary ~shifted =
  let get scores ~row ~half =
    Tensor.Typed.F32.get scores [: row; half :] |> F32.box |> Float32.to_float
  in
  let batch = (Tensor.Typed.dims ordinary).:(0) in
  let total = ref 0. in
  for row = 0 to batch - 1 do
    let left =
      if first && row = 0 then get ordinary ~row ~half:0 else get shifted ~row ~half:1
    in
    total := !total +. left +. get ordinary ~row ~half:1
  done;
  !total /. Float.of_int (2 * batch)
;;

let%expect_test "The second half predicts the next targets even across batches" =
  let chunk offset =
    Tensor.Typed.I64.init_rows ~rows:2 ~columns:5 ~f:(fun ~row ~column ->
      I64.of_int (offset + (4 * row) + column))
  in
  let show x =
    let rows =
      List.init 2 ~f:(fun row ->
        List.init 5 ~f:(fun column ->
          Tensor.Typed.I64.get x [: row; column :] |> I64.to_int_trunc))
    in
    print_s [%sexp (rows : int list list)]
  in
  let first = chunk 0 in
  show (shift ~previous:None first);
  [%expect {| ((0 1 2 3 4) (2 3 4 5 6)) |}];
  show (shift ~previous:(Some first) (chunk 8));
  [%expect {| ((6 7 8 9 10) (10 11 12 13 14)) |}]
;;

let%expect_test "Only the first row of the stream keeps both original halves" =
  let ordinary = Tensor.Typed.of_list2_exn Float32 [ [ 1.s; 2.s ]; [ 3.s; 4.s ] ] in
  let shifted = Tensor.Typed.of_list2_exn Float32 [ [ 50.s; 5.s ]; [ 60.s; 7.s ] ] in
  print_s [%sexp (mean ~first:true ~ordinary ~shifted : float)];
  [%expect {| 3.5 |}];
  print_s [%sexp (mean ~first:false ~ordinary ~shifted : float)];
  [%expect {| 4.5 |}]
;;
