open! Core
open! Ox
open! Fox_core

type t =
  { ids : Value.t [@shape [ classes ]]
  ; targets : Value.t [@shape [ batch; time ]]
  }
[@@deriving fox]

module Frequency = struct
  type phase =
    | Counting of
        { counts : int array
        ; remaining : int
        }
    | Frozen of int iarray

  type t =
    { vocabulary : int
    ; mutable phase : phase
    }

  let create ~vocabulary ~labels =
    if vocabulary < 1 || labels < 1
    then invalid_arg "Expected a nonempty frequency prefix";
    let counts = Array.create ~len:vocabulary 0 in
    { vocabulary; phase = Counting { counts; remaining = labels } }
  ;;

  let rank counts =
    let ids =
      Array.init (Array.length counts) ~f:Fn.id
      |> Array.filter ~f:(fun id -> counts.(id) > 0)
    in
    Array.sort ids ~compare:(fun a b ->
      match Int.compare counts.(b) counts.(a) with
      | 0 -> Int.compare a b
      | by_count -> by_count);
    Iarray.of_array ids
  ;;

  let observe t windows =
    match t.phase with
    | Frozen _ -> ()
    | Counting { counts; remaining } ->
      let ~rows, ~width =
        match Tensor.dims windows with
        | [: count; rows; width :] when width > 1 -> ~rows:(count * rows), ~width
        | dims ->
          raise_s [%message "Expected [count; batch; time + 1]" (dims : int iarray)]
      in
      let windows =
        Tensor.reshape windows ~dims:[: rows; width :] |> Tensor.to_typed_exn Int64
      in
      let time = width - 1 in
      let n = Int.min remaining (rows * time) in
      let bound = I64.of_int (Array.length counts) in
      for i = 0 to n - 1 do
        (* Column zero is a context token, often the previous row's last label. *)
        let id = Tensor.Typed.I64.get windows [: i / time; (i % time) + 1 :] in
        if I64.O.(id < #0L || id >= bound)
        then raise_s [%message "Invalid frequency target" (I64.box id : int64)];
        let k = I64.to_int_trunc id in
        counts.(k) <- counts.(k) + 1
      done;
      t.phase
      <- (if remaining = n
          then Frozen (rank counts)
          else Counting { counts; remaining = remaining - n })
  ;;

  let order t ~vocabulary =
    if t.vocabulary <> vocabulary
    then invalid_arg "Frequency vocabulary does not match the classifier";
    match t.phase with
    | Counting _ -> [::]
    | Frozen ids -> ids
  ;;
end

type sampling =
  | Rotating
  | Corrected
  | Stratified of Frequency.t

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
    (* Condition on the exact set before uniformly sampling its complement. *)
    let exact = !used in
    if exact = classes && classes < vocabulary
    then invalid_arg "Need at least one negative slot to estimate the full partition";
    if classes = vocabulary
    then rotating ()
    else (
      let state = Random.State.make [| 0x51cc; seed; step; replicas; replica |] in
      (* Partial Fisher–Yates on the complement, uniform without replacement. Filling the
         pool once bounds runtime when nearly every class is needed. *)
      let pool = Array.create_local ~len:(vocabulary - exact) 0 in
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
    exact
  in
  let corrected () =
    let exact = negative_sample () in
    let log_weight =
      if classes = vocabulary
      then 0.s
      else
        Float.log (Float.of_int (vocabulary - exact) /. Float.of_int (classes - exact))
        |> Float32.of_float
    in
    Tensor.init Float32 ~dims:[: output :] ~f:(fun index ->
      if index.:(0) < exact || index.:(0) = classes then 0.s else log_weight)
    |> Value.of_tensor
    |> Option.some
  in
  let log_inverse =
    match sampling with
    | Rotating ->
      rotating ();
      None
    | Corrected -> corrected ()
    | Stratified prefix ->
      let order = Frequency.order prefix ~vocabulary in
      (* As in modded-nanoGPT #461, the exact band includes every target and the remaining
         classes have a single conditional inclusion probability. Here the band grows in
         proportion to spare slots. A duplicate never takes two slots. *)
      let limit = !used + ((classes - !used) / 3) in
      let i = ref 0 in
      while classes < vocabulary && !used < limit && !i < Iarray.length order do
        ignore (include_id order.:(!i) : int);
        Int.incr i
      done;
      corrected ()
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

  let%expect_test "the ranking counts only training labels and freezes before the next \
                   draw"
    =
    let prefix = Frequency.create ~vocabulary:13 ~labels:8 in
    let draw ~sampling =
      let ~selection, ~log_inverse =
        draw
          ~sampling
          ~seed:777
          ~reserve_last:true
          ~vocabulary:14
          ~classes:10
          ~step:3
          ~replicas:1
          ~replica:0
          windows
      in
      let ids = Value.to_tensor_exn selection.ids in
      let correction = Option.value_exn log_inverse |> Value.to_tensor_exn in
      let weights =
        List.init 10 ~f:(fun i ->
          Tensor.get_exn Float32 correction [: i :]
          |> Float32.to_float
          |> Float.exp
          |> Float.round_decimal ~decimal_digits:5)
      in
      let targets = Value.to_tensor_exn selection.targets in
      print_s [%message (ids : Tensor.t) (targets : Tensor.t) (weights : float list)]
    in
    let observe rows =
      Tensor.of_list2_exn Int64 rows
      |> Tensor.reshape ~dims:[: 1; 2; 4 :]
      |> Frequency.observe prefix
    in
    draw ~sampling:Corrected;
    [%expect
      {|
      ((ids (7 2 4 5 0 6 11 9 1 13)) (targets ((0 1) (0 2)))
       (weights (1 1 1 1.66667 1.66667 1.66667 1.66667 1.66667 1.66667 1)))
      |}];
    observe [ [ 0L; 6L; 6L; 7L ]; [ 0L; 7L; 4L; 3L ] ];
    draw ~sampling:(Stratified prefix);
    [%expect
      {|
      ((ids (7 2 4 5 0 6 11 9 1 13)) (targets ((0 1) (0 2)))
       (weights (1 1 1 1.66667 1.66667 1.66667 1.66667 1.66667 1.66667 1)))
      |}];
    (* Only the first two successors count. Token 7 is already a target, so after 6 the
       second extra slot goes to 3, the lowest ID among those tied at one hit. *)
    observe [ [ 0L; 8L; 5L; 0L ]; [ 0L; 0L; 0L; 0L ] ];
    draw ~sampling:(Stratified prefix);
    [%expect
      {|
      ((ids (7 2 4 6 3 10 12 9 0 13)) (targets ((0 1) (0 2)))
       (weights (1 1 1 1 1 2 2 2 2 1)))
      |}];
    observe [ [ 0L; 0L; 0L; 0L ]; [ 0L; 0L; 0L; 0L ] ];
    draw ~sampling:(Stratified prefix);
    [%expect
      {|
      ((ids (7 2 4 6 3 10 12 9 0 13)) (targets ((0 1) (0 2)))
       (weights (1 1 1 1 1 2 2 2 2 1)))
      |}]
  ;;

  let%expect_test "averaging the ten possible tails recovers the full partition" =
    let prefix = Frequency.create ~vocabulary:8 ~labels:1 in
    Tensor.of_list2_exn Int64 [ [ 1L; 6L ] ]
    |> Tensor.reshape ~dims:[: 1; 1; 2 :]
    |> Frequency.observe prefix;
    (* Two observed labels and one frequent class leave five unobserved IDs. Choose two of
       them. The copy gate occupies its own slot. *)
    let windows = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ 0L; 7L; 2L ] ]) in
    let outcomes =
      List.init 128 ~f:(fun step ->
        let ~selection, ~log_inverse =
          draw
            ~sampling:(Stratified prefix)
            ~seed:10
            ~reserve_last:true
            ~vocabulary:9
            ~classes:6
            ~step:(step + 1)
            ~replicas:1
            ~replica:0
            windows
        in
        let ids = Value.to_tensor_exn selection.ids in
        let correction = Option.value_exn log_inverse |> Value.to_tensor_exn in
        let id i = Tensor.get_exn Int64 ids [: i :] |> Int64.to_int_exn in
        let mass i =
          let label = id i + 1 in
          let inverse = Tensor.get_exn Float32 correction [: i :] |> Float32.to_float in
          Float.exp inverse *. Float.of_int (label * label)
        in
        let partition = List.sum (module Float) (List.init 6 ~f:mass) ~f:Fn.id in
        ~tail:(List.sort [ id 3; id 4 ] ~compare:Int.compare), ~partition)
      |> List.dedup_and_sort
           ~compare:(fun (~tail:a, ~partition:_) (~tail:b, ~partition:_) ->
             [%compare: int list] a b)
    in
    let tails = List.length outcomes in
    let mean =
      List.sum (module Float) outcomes ~f:(fun (~tail:_, ~partition) -> partition)
      /. Float.of_int tails
      |> Float.round_decimal ~decimal_digits:4
    in
    print_s [%message (tails : int) (mean : float)];
    [%expect {| ((tails 10) (mean 285)) |}]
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
