open! Core
open! Ox
open! Fox_core

type t =
  { ids : Value.t [@shape [ classes ]]
  ; targets : Value.t [@shape [ batch; time ]]
  }
[@@deriving fox]

(* The windows are already on the host. Renumber all observed targets first, including the
   last target in each row, then add distinct negative classes. Do not shift the inputs or
   include a label across a row boundary. *)
let create ~vocabulary ~classes ~replica ~replicas ~step windows =
  if classes <= 0 || classes > vocabulary
  then raise_s [%message "Invalid candidate count" (classes : int) (vocabulary : int)];
  let rows, columns =
    match Value.dims windows with
    | [: rows; width :] when rows > 0 && width > 1 -> rows, width - 1
    | dims -> raise_s [%message "Expected nonempty token windows" (dims : int iarray)]
  in
  let windows = Value.to_typed_tensor_exn Int64 windows in
  let position = Array.create_local ~len:vocabulary (-1) in
  let ids = Array.create_local ~len:classes 0 in
  let used = ref 0 in
  let include_id id =
    match position.(id) with
    | -1 ->
      if !used = classes
      then raise_s [%message "More distinct targets than sampled classes" (classes : int)];
      let slot = !used in
      ids.(slot) <- id;
      position.(id) <- slot;
      Int.incr used;
      slot
    | slot -> slot
  in
  let targets =
    let bound = I64.of_int vocabulary in
    Tensor.Typed.I64.init_rows ~rows ~columns ~f:(fun ~row ~column ->
      let id = Tensor.Typed.I64.get windows [: row; column + 1 :] in
      if I64.O.(id < #0L || id >= bound)
      then
        raise_s
          [%message
            "Invalid sampled target" (row : int) (column : int) (I64.box id : int64)];
      I64.of_int (include_id (I64.to_int_trunc id)))
    |> Value.of_typed_tensor
  in
  (* The prime stride from modded-nanoGPT permutes the padded GPT-2 vocabulary. Use unit
     stride when the vocabulary is a multiple of that prime. The absolute microbatch
     number makes the stream reproducible on resume. *)
  let stride = if vocabulary % 20_011 = 0 then 1 else 20_011 % vocabulary in
  (* Space replicas evenly along the permutation, then advance by one token ID per
     microbatch. A jump of [classes * replicas] could always land on the same start. *)
  let offset = replica * vocabulary / replicas * stride % vocabulary in
  let next = ref ((((step - 1) % vocabulary) + offset) % vocabulary) in
  while !used < classes do
    ignore (include_id !next : int);
    next := (!next + stride) % vocabulary
  done;
  let ids =
    Tensor.Typed.I64.init_flat ~dims:[: classes :] ~f:(fun i -> I64.of_int ids.(i))
    |> Value.of_typed_tensor
  in
  { ids; targets }
;;

module%test _ = struct
  let windows =
    Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 8L; 7L; 2L ]; [ 1L; 7L; 4L ] ])
  ;;

  let%expect_test "all targets fit once, and the shared negatives vary by replica and \
                   step"
    =
    let show ~step ~replica =
      let { ids; targets } =
        create ~vocabulary:11 ~classes:5 ~step ~replicas:2 ~replica windows
      in
      print_s
        [%message
          (Value.to_tensor_exn ids : Tensor.t) (Value.to_tensor_exn targets : Tensor.t)]
    in
    show ~step:1 ~replica:0;
    [%expect
      {|
      (("Value.to_tensor_exn ids" (7 2 4 0 6))
       ("Value.to_tensor_exn targets" ((0 1) (0 2))))
      |}];
    show ~step:1 ~replica:1;
    [%expect
      {|
      (("Value.to_tensor_exn ids" (7 2 4 10 1))
       ("Value.to_tensor_exn targets" ((0 1) (0 2))))
      |}];
    show ~step:2 ~replica:0;
    [%expect
      {|
      (("Value.to_tensor_exn ids" (7 2 4 1 3))
       ("Value.to_tensor_exn targets" ((0 1) (0 2))))
      |}]
  ;;

  let%expect_test "replica windows move even when they tile the vocabulary" =
    let windows = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 0L ] ]) in
    let show ~step ~replica =
      let { ids; targets = _ } =
        create ~vocabulary:20 ~classes:5 ~step ~replicas:4 ~replica windows
      in
      print_s [%sexp (Value.to_tensor_exn ids : Tensor.t)]
    in
    show ~step:1 ~replica:0;
    [%expect {| (0 11 2 13 4) |}];
    show ~step:1 ~replica:1;
    [%expect {| (0 15 6 17 8) |}];
    show ~step:2 ~replica:0;
    [%expect {| (0 1 12 3 14) |}]
  ;;

  let%expect_test "a missing positive cannot silently become a different target" =
    Expect_test_helpers_core.require_does_raise (fun () ->
      create ~vocabulary:11 ~classes:2 ~replicas:1 ~replica:0 ~step:1 windows);
    [%expect {| ("More distinct targets than sampled classes" (classes 2)) |}]
  ;;
end
