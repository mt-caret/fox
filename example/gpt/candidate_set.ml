open! Core
open! Ox
open! Fox_core

type t =
  { ids : Value.t [@shape [ classes ]]
  ; targets : Value.t [@shape [ batch; time ]]
  }
[@@deriving fox]

type sampling =
  | Rotating
  | Corrected

(* The windows are already on the host. Renumber all observed targets first, including the
   last target in each row, then add distinct negative classes. Do not shift the inputs or
   include a label across a row boundary. *)
let draw
  ~sampling
  ~seed
  ~reserve_last
  ~vocabulary
  ~classes
  ~replica
  ~replicas
  ~step
  windows
  =
  (* The optional pointer gate always occupies the final slot. It never competes with
     training targets and is outside the sampled population. *)
  let output = classes in
  let classes = classes - Bool.to_int reserve_last in
  let vocabulary = vocabulary - Bool.to_int reserve_last in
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
  let rotating () =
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
    done
  in
  let negative_sample () =
    (* Condition on this microbatch's positives. No later targets enter the draw. *)
    let positives = !used in
    if positives = classes && classes < vocabulary
    then invalid_arg "Need at least one negative slot to estimate the full partition";
    if classes = vocabulary
    then rotating ()
    else (
      let state = Random.State.make [| 0x51cc; seed; step; replicas; replica |] in
      (* Partial Fisher–Yates on the complement, uniform without replacement. Filling the
         pool once bounds runtime when nearly every class is needed. *)
      let pool = Array.create_local ~len:(vocabulary - positives) 0 in
      let total = ref 0 in
      for id = 0 to vocabulary - 1 do
        if position.(id) < 0
        then (
          pool.(!total) <- id;
          Int.incr total)
      done;
      while !used < classes do
        let index = Random.State.int state !total in
        ignore (include_id pool.(index) : int);
        Int.decr total;
        pool.(index) <- pool.(!total)
      done);
    positives
  in
  let log_inverse =
    match sampling with
    | Rotating ->
      rotating ();
      None
    | Corrected ->
      let positives = negative_sample () in
      let log_weight =
        if classes = vocabulary
        then 0.s
        else
          Float.log
            (Float.of_int (vocabulary - positives) /. Float.of_int (classes - positives))
          |> Float32.of_float
      in
      Tensor.init Float32 ~dims:[: output :] ~f:(fun index ->
        if index.:(0) < positives || index.:(0) = classes then 0.s else log_weight)
      |> Value.of_tensor
      |> Option.some
  in
  let ids =
    Tensor.Typed.I64.init_flat ~dims:[: output :] ~f:(fun i ->
      I64.of_int (if i = classes then vocabulary else ids.(i)))
    |> Value.of_typed_tensor
  in
  ~selection:{ ids; targets }, ~log_inverse
;;

let create ~vocabulary ~classes ~replica ~replicas ~step windows =
  let ~selection, ~log_inverse:_ =
    draw
      ~sampling:Rotating
      ~seed:0
      ~reserve_last:false
      ~vocabulary
      ~classes
      ~replica
      ~replicas
      ~step
      windows
  in
  selection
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

  let%expect_test "the exact classes and the gate have unit weight" =
    let show ~vocabulary ~reserve_last =
      let ~selection, ~log_inverse =
        draw
          ~sampling:Corrected
          ~seed:1337
          ~reserve_last
          ~vocabulary
          ~classes:8
          ~step:3
          ~replicas:1
          ~replica:0
          windows
      in
      let ids = Value.to_tensor_exn selection.ids in
      let correction = Option.value_exn log_inverse |> Value.to_tensor_exn in
      let weights =
        List.init 8 ~f:(fun i ->
          Tensor.get_exn Float32 correction [: i :]
          |> Float32.to_float
          |> Float.exp
          |> Float.round_decimal ~decimal_digits:5)
      in
      let distinct =
        List.init 8 ~f:(fun i -> Tensor.get_exn Int64 ids [: i :] |> Int64.to_int_exn)
        |> Int.Set.of_list
        |> Set.length
      in
      let exact =
        List.filter_mapi weights ~f:(fun i w ->
          Option.some_if
            Float.(w = 1.)
            (Tensor.get_exn Int64 ids [: i :] |> Int64.to_int_exn))
      in
      let total = List.sum (module Float) weights ~f:Fn.id in
      print_s
        [%message
          (distinct : int) (exact : int list) (weights : float list) (total : float)]
    in
    show ~vocabulary:12 ~reserve_last:true;
    [%expect
      {| ((distinct 8) (exact (7 2 4 11)) (weights (1 1 1 2 2 2 2 1)) (total 12)) |}];
    show ~vocabulary:8 ~reserve_last:false;
    [%expect
      {|
      ((distinct 8) (exact (7 2 4 5 0 3 6 1)) (weights (1 1 1 1 1 1 1 1))
       (total 8))
      |}]
  ;;

  let%expect_test "a proper subsample needs a negative wherever the tail is nonempty" =
    Expect_test_helpers_core.require_does_raise (fun () ->
      draw
        ~sampling:Corrected
        ~seed:1
        ~reserve_last:true
        ~vocabulary:12
        ~classes:4
        ~replica:0
        ~replicas:1
        ~step:1
        windows);
    [%expect
      {|
      (Invalid_argument
       "Need at least one negative slot to estimate the full partition")
      |}]
  ;;

  let%expect_test "a missing positive cannot silently become a different target" =
    Expect_test_helpers_core.require_does_raise (fun () ->
      create ~vocabulary:11 ~classes:2 ~replicas:1 ~replica:0 ~step:1 windows);
    [%expect {| ("More distinct targets than sampled classes" (classes 2)) |}]
  ;;
end
