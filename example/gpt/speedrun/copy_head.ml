open! Core
open! Ox
open! Fox_core

type t =
  { query : Value.t [@shape [ width; depth ]]
  ; key : Value.t [@shape [ width; depth ]]
  ; gain : Value.t [@shape [ depth ]]
  }
[@@deriving fox]

let create ~width ~depth ~seed =
  let weights stream =
    Fox_random.normal
      ~type_:Float32
      ~std:(Float.sqrt (0.33 /. Float.of_int width))
      ~dims:[: width; depth :]
      (Fox_random.fold_in (Fox_random.key seed) stream)
  in
  { query = weights 5
  ; key = weights 6
  ; gain = Tensor.Typed.F32.create ~dims:[: depth :] #1.s |> Value.of_typed_tensor
  }
;;

module Window = struct
  type t =
    | Row
    | Pairs
    | Tail of
        { length : int
        ; groups : int
        }
  [@@deriving sexp_of]

  let check t ~batch ~time ~sample_groups =
    if batch <= 0 || sample_groups <= 0 || batch % sample_groups <> 0
    then invalid_arg "Expected equally sized sampling groups";
    match t with
    | Row -> ()
    | Pairs ->
      if batch / sample_groups % 2 <> 0
      then invalid_arg "Each local sampling group must contain complete copy windows"
    | Tail { length; groups } ->
      if length <= 0 || length > time
      then invalid_arg "Copy tail must fit in the preceding row";
      if groups <= 0 || batch % groups <> 0 || batch / groups < 2
      then invalid_arg "A copy tail needs at least two rows per group";
      if sample_groups <> 1 && sample_groups <> groups
      then invalid_arg "Copy tails must reset at each sampling group"
  ;;

  let initial_rows t ~batch ~time =
    check t ~batch ~time ~sample_groups:1;
    match t with
    | Row -> 1
    | Pairs -> 2
    | Tail { length = _; groups } -> batch / groups
  ;;
end

let%fox mass
  ~(groups : (int[@static]))
  ~(inputs : (Value.t[@shape [ batch; length ]]))
  ~(observed : (Value.t[@shape [ batch; time ]]))
  (scores : (Value.t[@shape [ batch; time; length ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let dims = Value.dims scores in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let length = dims.:(2) in
  let tail = length - time in
  let current x = if tail = 0 then x else Value.slice x ~dim:1 ~start:tail ~stop:length in
  let queries x = Value.reshape x ~dims:[: batch; time; 1 :] |> Value.broadcast ~dims in
  let keys x = Value.reshape x ~dims:[: batch; 1; length :] |> Value.broadcast ~dims in
  let positions =
    let positions = Tensor.indices (Iarray.init length ~f:Fn.id) |> Value.of_tensor in
    if tail = 0
    then Value.broadcast positions ~dims:(Value.dims inputs)
    else (
      (* Put absent keys at the start of each group after the last real query. Mask them
         before softmax even when a requested label is the padding value zero. *)
      let first =
        Tensor.indices (Iarray.init length ~f:(fun i -> if i < tail then length else i))
        |> Value.of_tensor
        |> Value.reshape ~dims:[: 1; length :]
      in
      let rows = batch / groups in
      let others = Value.broadcast positions ~dims:[: rows - 1; length :] in
      Value.concat [ first; others ] ~dim:0
      |> Value.broadcast ~dims:[: groups; rows; length :]
      |> Value.reshape ~dims:(Value.dims inputs))
  in
  let starts = (Prediction.document_starts [@fox]) inputs in
  let documents = Value.cumsum (Value.cast starts Int64) ~dim:1 in
  let same_document = Value.eq (queries (current documents)) (keys documents) in
  let future = Value.lt (queries (current positions)) (keys positions) in
  let constant n = Value.broadcast (Value.scalar_like scores n) ~dims in
  let blocked = constant Float.neg_infinity in
  let scores = Value.select ~mask:same_document ~on_true:scores ~on_false:blocked in
  let scores = Value.select ~mask:future ~on_true:blocked ~on_false:scores in
  let attention = Value.softmax scores ~dim:2 in
  (* Labels are used only for scoring the distribution. Repeated occurrences of a token
     all contribute to its probability. *)
  let matches = Value.eq (keys inputs) (queries observed) in
  Value.select ~mask:matches ~on_true:attention ~on_false:(constant 0.)
  |> Value.sum ~dims:(`Just [ 2 ])
;;

let%fox probability
  ~(window : (Window.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(observed : (Value.t[@shape [ batch; time ]]))
  ({ query; key; gain } : t)
  (hidden : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let round x = if bf16 then Value.cast x Bfloat16 else x in
  let project ~weight ~gain =
    (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight:(round weight) hidden
    |> fun value ->
    Value.cast value Float32
    |> (Fox_nn.rms_norm ~eps:1e-5 () [@fox]) ~weight:gain
    |> round
  in
  let ones = Value.broadcast (Value.scalar_like gain 1.) ~dims:(Value.dims gain) in
  let depth = (Value.dims gain).:(0) in
  let original = Value.dims inputs in
  let batch = original.:(0) in
  let time = original.:(1) in
  Window.check window ~batch ~time ~sample_groups:1;
  let pair x =
    match window with
    | Row | Tail _ -> x
    | Pairs ->
      let dims = Iarray.set (Value.dims x) 0 (batch / 2) in
      Value.reshape x ~dims:(Iarray.set dims 1 (time * 2))
  in
  (* The raw IDs and projected keys move together. Only inputs participate in the overlap.
     Each shared key receives gradients from both rows. *)
  let history x =
    match window with
    | Row | Pairs -> pair x
    | Tail { length; groups } ->
      let dims = Value.dims x in
      let rows = batch / groups in
      let grouped = Iarray.append [: groups; rows :] (Iarray.subo dims ~pos:1) in
      let padding =
        Iarray.init (Iarray.length grouped) ~f:(fun dim ->
          ~before:(if dim = 1 then 1 else 0), ~after:0)
      in
      let previous =
        Value.reshape x ~dims:grouped
        |> Value.slice ~dim:1 ~start:0 ~stop:(rows - 1)
        |> Value.slice ~dim:2 ~start:(time - length) ~stop:time
        |> Value.pad ~padding
        |> Value.reshape ~dims:(Iarray.set dims 1 length)
      in
      Value.concat [ previous; x ] ~dim:1
  in
  let groups =
    match window with
    | Row | Pairs -> 1
    | Tail { groups; length = _ } -> groups
  in
  let q = project ~weight:query ~gain |> pair in
  let k = project ~weight:key ~gain:ones |> history in
  Value.matmul ~precision:`Highest ~out_type:(T Float32) q (Value.transpose k)
  |> fun scores ->
  Value.scale scores (1. /. Float.sqrt (Float.of_int depth))
  |> (mass ~groups [@fox]) ~inputs:(history inputs) ~observed:(pair observed)
  |> fun p ->
  match window with
  | Row | Tail _ -> p
  | Pairs -> Value.reshape p ~dims:original
;;

let%fox gap
  ~(online : (bool[@static]))
  ?(gate_id : (Value.t[@shape [ batch; time; 1 ]]) option)
  ~(targets : (Value.t[@shape [ batch; time ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let dims = Value.dims logits in
  let stop = dims.:(2) in
  let score x =
    let x =
      match online with
      | false -> x
      | true ->
        Value.For_backend.soft_cap x ~limit:15. ~part:`Value
        |> fun x -> Value.cast x Float32
    in
    Value.reshape x ~dims:(Value.dims targets)
  in
  let indices = Value.reshape targets ~dims:(Iarray.set dims 2 1) in
  let target = Value.take_along_axis logits ~dim:2 ~indices |> score in
  let gate =
    match gate_id with
    | None -> Value.slice logits ~dim:2 ~start:(stop - 1) ~stop |> score
    | Some indices -> Value.take_along_axis logits ~dim:2 ~indices |> score
  in
  Value.sub gate target
;;

(* Reserve the last class for the copy head. With bounded logits z, a copy logit g and a
   distribution C on previous inputs, the probability of y is (exp(z_y) + C(y) exp(g)) /
   (sum_i exp(z_i) + exp(g)). Keep the ordinary sparse loss for the denominator and add
   the correction only for the next-token numerator. The exponential is bounded by
   exp(30). *)
let%fox bonus_per_token
  ~(online : (bool[@static]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  ~(probability : (Value.t[@shape [ batch; time ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let one =
    Value.broadcast (Value.scalar_like probability 1.) ~dims:(Value.dims targets)
  in
  let odds = Value.exp ((gap ~online [@fox]) ~targets logits) in
  Value.add one (Value.mul odds probability) |> Value.log
;;

let%fox bonus
  ~(online : (bool[@static]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  ~(probability : (Value.t[@shape [ batch; time ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape []])
  =
  (bonus_per_token ~online [@fox]) ~targets ~probability logits |> Value.mean
;;

(* Given the observed token, infer which part of the mixture predicted it. The classifier
   gradient has two targets weighted by this posterior. Freeze that split when
   differentiating and keep the exact first derivative for the pointer in [bonus]. This
   avoids two further writes to the wide logits. Restrict this path to first-order
   training. *)
let%fox grouped_joint_loss
  ~(online : (bool[@static]))
  ?(raw : (Value.t[@shape [ groups; rows; classes ]]) option)
  ~(probability : (Value.t[@shape [ batch; time ]]))
  ~(labels : (Value.t[@shape [ groups; rows; n ]]))
  ~(weights : (Value.t[@shape [ groups; rows; n ]]))
  (logits : (Value.t[@shape [ groups; rows; classes ]]))
  : (Value.t[@shape []])
  =
  let dims = Value.dims logits in
  let cls = dims.:(2) in
  let unit_column = Iarray.set dims 2 1 in
  let grouped = [: dims.:(0); dims.:(1) :] in
  (* Keep the scalar pointer pullback in the same layout as the attention rows. Regroup
     only one number per token for the sparse classifier and the final mean. *)
  let native = Value.dims probability in
  let separate = not (Iarray.equal Int.equal native grouped) in
  let pointer_dims = if separate then native else unit_column in
  let pointer x = Value.reshape x ~dims:pointer_dims in
  let column x = if separate then Value.reshape x ~dims:unit_column else x in
  let targets =
    Value.slice labels ~dim:2 ~start:0 ~stop:1 |> Value.reshape ~dims:grouped
  in
  (* The sampled denominator may add a log weight to negative classes. The primary label
     and gate are both exact. Reading these two scores before correction leaves the dense
     adjusted logits private to the sparse loss. *)
  let gate_id = Value.broadcast (Value.of_i64 (I64.of_int (cls - 1))) ~dims:unit_column in
  let diff =
    (* A slice can be fused into a later use of the posterior, keeping the grouped logits
       live across the sparse pullback. Read both scores by index here. Only these stopped
       logits use this path, so the gate read needs no scatter. *)
    let gate_id = Option.some_if separate gate_id in
    match raw with
    | None -> (gap ~online [@fox]) ?gate_id ~targets (Value.stop_gradient logits)
    | Some raw -> (gap ~online:true [@fox]) ?gate_id ~targets (Value.stop_gradient raw)
  in
  let diff = pointer diff in
  let probability = pointer probability in
  let ~target, ~gate, ~odds =
    match online, raw with
    (* Online and sampled losses already cap the scores. Keep the target as the origin, so
       its logit is always zero and its exponential is one. *)
    | true, _ | false, Some _ -> ~target:None, ~gate:diff, ~odds:(Value.exp diff)
    | false, None ->
      (* Subtract the larger score before exponentiating. At zero copy mass keep the
         target as the origin, preserving the one-sided derivative -exp(diff). *)
      let constant x =
        Value.broadcast (Value.scalar_like diff x) ~dims:(Value.dims diff)
      in
      let zero = constant 0. in
      let missing = Value.eq probability zero in
      let shift x ~at_zero_mass =
        Value.select ~mask:missing ~on_true:at_zero_mass ~on_false:(Value.minimum x zero)
      in
      let target = shift (Value.neg diff) ~at_zero_mass:zero in
      let gate = shift diff ~at_zero_mass:diff in
      let odds = Value.exp gate in
      (* Only zero copy mass can give a positive gate here. When its derivative overflows,
         discard it before forming 0 * infinity. *)
      let overflow = Value.eq odds (constant Float.infinity) in
      let odds = Value.select ~mask:overflow ~on_true:zero ~on_false:odds in
      ~target:(Some target), ~gate, ~odds
  in
  let base =
    match target with
    | None -> Value.broadcast (Value.scalar_like diff 1.) ~dims:pointer_dims
    | Some target -> Value.exp target
  in
  let numerator = Value.mul probability odds in
  let total = Value.add base numerator in
  let weight = Value.slice weights ~dim:2 ~start:0 ~stop:1 in
  let posterior = Value.stop_gradient (Value.div numerator total) in
  let copy = Value.mul weight (column posterior) in
  let regular = Value.sub weight copy in
  let n = (Value.dims weights).:(2) in
  let parts : Value.t Nonempty_list.t =
    if n = 1
    then [ regular; copy ]
    else [ regular; Value.slice weights ~dim:2 ~start:1 ~stop:n; copy ]
  in
  let weights = Value.concat parts ~dim:2 in
  let targets = Value.concat [ labels; gate_id ] ~dim:2 in
  let soft_cap = Option.some_if online 15. in
  let loss =
    (Fox_loss.Sparse.weighted_cross_entropy ~online ?soft_cap () [@fox])
      ~targets
      ~weights
      logits
  in
  (* Undo the posterior-weighted logits already included in the sparse loss. Keep the same
     shift as [total] to avoid subtracting two large, nearly equal scores. *)
  let correction =
    let gate = Value.mul copy (column gate) in
    match target with
    | None -> gate
    | Some target -> Value.add (Value.mul regular (column target)) gate
  in
  let bonus = Value.sub (Value.mul weight (column (Value.log total))) correction in
  Value.sub loss (Value.mean bonus)
;;

let%fox joint_loss
  ~(online : (bool[@static]))
  ?(raw : (Value.t[@shape [ batch; time; classes ]]) option)
  ~(probability : (Value.t[@shape [ batch; time ]]))
  ~(labels : (Value.t[@shape [ batch; time; n ]]))
  ~(weights : (Value.t[@shape [ batch; time; n ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape []])
  =
  (grouped_joint_loss ~online [@fox]) ?raw ~probability ~labels ~weights logits
;;

let%expect_test "copy mass is causal and stays within the current document" =
  let mass = Fox.jit ~result:`Host (mass ~groups:1) in
  let sequence xs =
    Tensor.indices xs |> Tensor.reshape ~dims:[: 1; 6 :] |> Value.of_tensor
  in
  let scores =
    Tensor.Typed.F32.create ~dims:[: 1; 6; 6 :] #0.s |> Value.of_typed_tensor
  in
  let inputs = sequence [: 7; 9; 7; 50_256; 7; 7 :] in
  let observed = sequence [: 9; 9; 7; 7; 7; 7 :] in
  print_s [%sexp (mass ~inputs ~observed scores : Value.t)];
  [%expect
    {| (Tensor ((0 0.5 0.666666687 0 0.5 0.666666687)) (dims (1 6)) (type_ Float32)) |}];
  (* Only change the final token. *)
  let inputs = sequence [: 7; 9; 7; 50_256; 7; 8 :] in
  print_s [%sexp (mass ~inputs ~observed scores : Value.t)];
  [%expect
    {| (Tensor ((0 0.5 0.666666687 0 0.5 0.333333343)) (dims (1 6)) (type_ Float32)) |}]
;;

let%expect_test "copying redistributes one class without changing total probability" =
  let logits =
    Tensor.of_list2_exn Float32 [ [ 0.s; 0.s; 0.s ] ]
    |> Tensor.reshape ~dims:[: 1; 1; 3 :]
    |> Value.of_tensor
  in
  let score ~target ~p =
    let targets =
      Tensor.indices [: target :] |> Tensor.reshape ~dims:[: 1; 1 :] |> Value.of_tensor
    in
    let probability =
      Tensor.Typed.F32.create ~dims:[: 1; 1 :] (F32.unbox p) |> Value.of_typed_tensor
    in
    let value =
      Fox.jit ~result:`Host (bonus ~online:false) ~targets ~probability logits
    in
    Float.exp (Value.to_float_exn value) /. 3.
  in
  let show x = Float.round_decimal x ~decimal_digits:6 in
  let left = score ~target:0 ~p:0.75s in
  let right = score ~target:1 ~p:0.25s in
  print_s [%message "" ~left:(show left : float) ~right:(show right : float)];
  [%expect {| ((left 0.583333) (right 0.416667)) |}];
  print_s [%message "" ~sum:(show (left +. right) : float)];
  [%expect {| (sum 1) |}]
;;

let%expect_test "the pointer gradient moves mass to earlier occurrences of the label" =
  let row ids =
    Tensor.indices ids |> Tensor.reshape ~dims:[: 1; 2 :] |> Value.of_tensor
  in
  let inputs = row [: 0; 1 :] in
  let targets = row [: 1; 0 :] in
  let%fox nll
    ~(scores : (Value.t[@shape [ 1; 2; 2 ]]))
    (logits : (Value.t[@shape [ 1; 2; 3 ]]))
    : (Value.t[@shape []])
    =
    let probability = (mass ~groups:1 [@fox]) ~inputs ~observed:targets scores in
    let credit = (bonus ~online:false [@fox]) ~targets ~probability logits in
    Value.sub ((Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits) credit
  in
  let zeros n =
    Tensor.Typed.F32.create ~dims:[: 1; 2; n :] #0.s |> Value.of_typed_tensor
  in
  let ~value, ~gradient:(~scores, logits) =
    Fox.jit ~result:`Host (Fox.grad_and_value nll) ~scores:(zeros 2) (zeros 3)
  in
  let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:6 in
  print_s [%message (loss : float)];
  [%expect {| (loss 0.89588) |}];
  (* The first label has no matching input. The second receives half the probability of
     the copy class. Show both derivatives in twelfths. *)
  let twelfths x =
    let tensor = Value.to_tensor_exn x in
    let width = (Tensor.dims tensor).:(2) in
    List.init 2 ~f:(fun i ->
      List.init width ~f:(fun j ->
        let g = Tensor.get_exn Float32 tensor [: 0; i; j :] |> Float32.to_float in
        Float.iround_nearest_exn (12. *. g)))
  in
  let scores = twelfths scores in
  let logits = twelfths logits in
  print_s [%message (scores : int list list) (logits : int list list)];
  [%expect {| ((scores ((0 0) (-1 1))) (logits ((2 -4 2) (-2 2 0)))) |}];
  let%fox joint
    ~(scores : (Value.t[@shape [ 1; 2; 2 ]]))
    (logits : (Value.t[@shape [ 1; 2; 3 ]]))
    : (Value.t[@shape []])
    =
    let probability = (mass ~groups:1 [@fox]) ~inputs ~observed:targets scores in
    let labels = Value.reshape targets ~dims:[: 1; 2; 1 :] in
    let weights =
      Value.broadcast (Value.scalar_like logits 1.) ~dims:(Value.dims labels)
    in
    (joint_loss ~online:false [@fox]) ~probability ~labels ~weights logits
  in
  let ~value, ~gradient:(~scores, logits) =
    Fox.jit ~result:`Host (Fox.grad_and_value joint) ~scores:(zeros 2) (zeros 3)
  in
  let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:6 in
  let scores = twelfths scores in
  let logits = twelfths logits in
  print_s [%message (loss : float) (scores : int list list) (logits : int list list)];
  [%expect {| ((loss 0.89588) (scores ((0 0) (-1 1))) (logits ((2 -4 2) (-2 2 0)))) |}]
;;

let%expect_test "correcting a negative preserves the raw target and gate pullback" =
  let labels =
    Tensor.indices [: 0 :] |> Tensor.reshape ~dims:[: 1; 1; 1 :] |> Value.of_tensor
  in
  let weights =
    Tensor.Typed.F32.create ~dims:[: 1; 1; 1 :] #1.s |> Value.of_typed_tensor
  in
  let offsets =
    Tensor.init Float32 ~dims:[: 3 :] ~f:(fun i -> if i.:(0) = 1 then 2.s else 0.s)
    |> Value.of_tensor
  in
  let%fox loss
    ~(read_raw : (bool[@static]))
    ~(probability : (Value.t[@shape [ 1; 1 ]]))
    (raw : (Value.t[@shape [ 1; 1; 3 ]]))
    : (Value.t[@shape []])
    =
    let scores =
      Value.cast (Value.For_backend.soft_cap raw ~limit:15. ~part:`Value) Float32
    in
    let logits = Value.add scores (Value.broadcast offsets ~dims:(Value.dims scores)) in
    let raw = Option.some_if read_raw raw in
    (joint_loss ~online:false [@fox]) ?raw ~probability ~labels ~weights logits
  in
  let show ~read_raw =
    let probability =
      Tensor.Typed.F32.create ~dims:[: 1; 1 :] #0.5s |> Value.of_typed_tensor
    in
    let raw =
      Tensor.init Bfloat16 ~dims:[: 1; 1; 3 :] ~f:(fun i ->
        Bfloat16.of_float
          (match i.:(2) with
           | 0 -> 20.
           | 1 -> 14.
           | _ -> 19.))
      |> Value.of_tensor
    in
    let ~value, ~gradient:(~probability, logits) =
      Fox.jit ~result:`Host (Fox.grad_and_value (loss ~read_raw)) ~probability raw
    in
    let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:5 in
    let pointer =
      Tensor.get_exn Float32 (Value.to_tensor_exn probability) [: 0; 0 :]
      |> Float32.to_float
      |> Float.round_decimal ~decimal_digits:5
    in
    let logits = Value.to_tensor_exn logits in
    let classifier =
      List.init 3 ~f:(fun i ->
        Tensor.get_exn Bfloat16 logits [: 0; 0; i :]
        |> Bfloat16.to_float
        |> Float.round_decimal ~decimal_digits:5)
    in
    print_s [%message (loss : float) (pointer : float) (classifier : float list)]
  in
  show ~read_raw:false;
  [%expect
    {| ((loss 0.79047) (pointer -0.56053) (classifier (-0.08496 0.16406 -0.0062))) |}];
  show ~read_raw:true;
  [%expect
    {| ((loss 0.79047) (pointer -0.56053) (classifier (-0.08496 0.16406 -0.0062))) |}]
;;

let%expect_test "copy windows respect document boundaries and local sample groups" =
  let windows =
    Tensor.of_list2_exn
      Int64
      [ [ 7L; 9L; 8L ]; [ 8L; 7L; 9L ]; [ 1L; 2L; 50_256L ]; [ 50_256L; 1L; 7L ] ]
    |> Value.of_tensor
  in
  let fill dims = Tensor.Typed.F32.create ~dims #0.s |> Value.of_typed_tensor in
  let head = { query = fill [: 2; 2 :]; key = fill [: 2; 2 :]; gain = fill [: 2 :] } in
  let hidden = fill [: 4; 2; 2 :] in
  let%fox show ~(window : (Window.t[@static])) (windows : (Value.t[@shape [ 4; 3 ]]))
    : (Value.t[@shape [ 4; 2 ]])
    =
    let ~ids:inputs, ~targets:observed = (Gpt.Gpt_inputs.tokens [@fox]) windows in
    (probability ~window ~bf16:false [@fox]) ~inputs ~observed head hidden
  in
  let show window =
    print_s [%sexp (Fox.jit ~result:`Host (show ~window) windows : Value.t)]
  in
  show Row;
  [%expect {| (Tensor ((0 0) (0 0) (0 0) (0 0)) (dims (4 2)) (type_ Float32)) |}];
  (* Row 2 sees both earlier tokens. The first document boundary of row 4 excludes token 1
     in row 3. The last target cannot copy token 7 from another pair. *)
  show Pairs;
  [%expect
    {| (Tensor ((0 0) (0.333333343 0.25) (0 0) (0 0)) (dims (4 2)) (type_ Float32)) |}];
  Expect_test_helpers_core.require_does_raise (fun () ->
    Window.check Pairs ~batch:6 ~sample_groups:2 ~time:2);
  [%expect
    {|
    (Invalid_argument
     "Each local sampling group must contain complete copy windows")
    |}]
;;

let%expect_test "a second-row query can differentiate earlier keys, never a future key" =
  let row ids =
    Tensor.indices ids |> Tensor.reshape ~dims:[: 2; 2 :] |> Value.of_tensor
  in
  let head = create ~width:2 ~depth:2 ~seed:35 in
  let hidden =
    Tensor.of_list2_exn Float32 [ [ 1.s; 3.s ]; [ 2.s; 1.s ]; [ 4.s; 3.s ]; [ 5.s; 7.s ] ]
    |> Tensor.reshape ~dims:[: 2; 2; 2 :]
    |> Value.of_tensor
  in
  let%fox score
    ~(paired : (bool[@static]))
    ~(inputs : (Value.t[@shape [ 2; 2 ]]))
    ~(observed : (Value.t[@shape [ 2; 2 ]]))
    (hidden : (Value.t[@shape [ 2; 2; 2 ]]))
    : (Value.t[@shape []])
    =
    let p =
      if paired
      then (probability ~window:Pairs ~bf16:false [@fox]) ~inputs ~observed head hidden
      else (
        let ids v = Value.reshape v ~dims:[: 1; 4 :] in
        (probability ~window:Row ~bf16:false [@fox])
          ~inputs:(ids inputs)
          ~observed:(ids observed)
          head
          (Value.reshape hidden ~dims:[: 1; 4; 2 :]))
    in
    Value.reshape p ~dims:[: 4 :]
    |> Value.slice ~dim:0 ~start:2 ~stop:3
    |> Value.reshape ~dims:[::]
  in
  let run ~paired ~inputs ~observed =
    let%fox f (x : (Value.t[@shape [ 2; 2; 2 ]])) : (Value.t[@shape []]) =
      (score ~paired [@fox]) ~inputs ~observed x
    in
    Fox.jit ~result:`Host (Fox.grad_and_value f) hidden
  in
  let inputs = row [: 7; 9; 8; 7 :] in
  let observed = row [: 9; 8; 7; 9 :] in
  let ~value, ~gradient = run ~paired:true ~inputs ~observed in
  let rounded x = Float.round_decimal x ~decimal_digits:5 in
  let flattened =
    let x = Value.to_typed_tensor_exn Float32 gradient |> Tensor.Typed.F32.to_iarray in
    List.init 8 ~f:(fun i -> rounded (Float32.to_float (F32.box x.:(i))))
  in
  print_s
    [%message
      ""
        ~probability:(rounded (Value.to_float_exn value) : float)
        ~gradient:(flattened : float list)];
  [%expect
    {|
    ((probability 0.33976)
     (gradient (0.00164 -0.00055 0.00802 -0.01605 0.01097 -0.01463 0 0)))
    |}];
  let check (~value:other, ~gradient:d) =
    let same a b = Tensor.allclose (Value.to_tensor_exn a) (Value.to_tensor_exn b) in
    print_s
      [%message "" ~value:(same other value : bool) ~gradient:(same d gradient : bool)]
  in
  check (run ~paired:false ~inputs ~observed);
  [%expect {| ((value true) (gradient true)) |}];
  check (run ~paired:true ~inputs:(row [: 7; 9; 8; 2 :]) ~observed:(row [: 3; 1; 7; 6 :]));
  [%expect {| ((value true) (gradient true)) |}]
;;

let%expect_test "grouped gate and pointer gradients follow the original token order" =
  let labels =
    Tensor.indices [: 0; 1; 0; 1 :]
    |> Tensor.reshape ~dims:[: 2; 2; 1 :]
    |> Value.of_tensor
  in
  let weights =
    Tensor.Typed.F32.create ~dims:[: 2; 2; 1 :] #1.s |> Value.of_typed_tensor
  in
  let probability =
    Tensor.of_list2_exn Float32 [ [ 0.s ]; [ 0.25s ]; [ 0.5s ]; [ 1.s ] ]
    |> Value.of_tensor
  in
  let logits =
    Tensor.init Float32 ~dims:[: 2; 2; 3 :] ~f:(fun i ->
      if i.:(2) = 2 then Float32.of_float (Float.log 2.) else 0.s)
    |> Value.of_tensor
  in
  let%fox loss
    ~(probability : (Value.t[@shape [ 4; 1 ]]))
    (logits : (Value.t[@shape [ 2; 2; 3 ]]))
    : (Value.t[@shape []])
    =
    (grouped_joint_loss ~online:false [@fox]) ~probability ~labels ~weights logits
  in
  let ~value, ~gradient:(~probability, logits) =
    Fox.jit ~result:`Host (Fox.grad_and_value loss) ~probability logits
  in
  (* For probability p the per-token loss is log 4 - log (1 + 2p). The two classifier
     groups each contain two consecutive one-token sequences. *)
  let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:6 in
  print_s [%message (loss : float)];
  [%expect {| (loss 0.836988) |}];
  let scaled x =
    let xs = Value.to_typed_tensor_exn Float32 x |> Tensor.Typed.F32.to_iarray in
    List.init (Iarray.length xs) ~f:(fun i ->
      Float.iround_nearest_exn (48. *. Float32.to_float (F32.box xs.:(i))))
  in
  print_s [%message "" ~pointer:(scaled probability : int list)];
  [%expect {| (pointer (-24 -16 -12 -8)) |}];
  print_s [%message "" ~classifier:(scaled logits : int list)];
  [%expect {| (classifier (-9 3 6 3 -5 2 -3 3 0 3 -1 -2)) |}]
;;

let%expect_test "a copy tail passes each row boundary once and stops at document starts" =
  let windows =
    Tensor.of_list2_exn
      Int64
      [ [ 3L; 3L; 0L; 2L; 4L ]
      ; [ 4L; 0L; 3L; 1L; 7L ]
      ; [ 7L; 3L; 8L; 50_256L; 1L ]
      ; [ 1L; 8L; 7L; 50_256L; 8L ]
      ]
    |> Value.of_tensor
  in
  let zeros dims = Tensor.Typed.F32.create ~dims #0.s |> Value.of_typed_tensor in
  let head = { query = zeros [: 2; 2 :]; key = zeros [: 2; 2 :]; gain = zeros [: 2 :] } in
  let hidden = zeros [: 4; 4; 2 :] in
  let%fox score ~(window : (Window.t[@static])) (windows : (Value.t[@shape [ 4; 5 ]]))
    : (Value.t[@shape [ 4; 4 ]])
    =
    let ~ids:inputs, ~targets:observed = (Gpt.Gpt_inputs.tokens [@fox]) windows in
    (probability ~window ~bf16:false [@fox]) ~inputs ~observed head hidden
  in
  let show window =
    print_s [%sexp (Fox.jit ~result:`Host (score ~window) windows : Value.t)]
  in
  (* Row zero has no history. Its padding must neither supply ID zero nor dilute ID 3. *)
  show Row;
  [%expect
    {|
    (Tensor ((1 0 0 0) (0 0 0 0) (0 0 0 0) (0 0 0 0)) (dims (4 4))
     (type_ Float32))
    |}];
  (* Only the first queries across the first two joins can copy the previous suffix. The
     marker in the third row cuts off ID 8 and is itself a key for the next row. *)
  show (Tail { length = 2; groups = 1 });
  [%expect
    {|
    (Tensor ((1 0 0 0) (0.333333343 0 0 0) (0.333333343 0 0 0) (0 0 0.25 0))
     (dims (4 4)) (type_ Float32))
    |}];
  show (Tail { length = 4; groups = 1 });
  [%expect
    {|
    (Tensor
     ((1 0 0 0) (0.200000003 0.333333343 0 0) (0.200000003 0 0 0) (0 0 0.25 0))
     (dims (4 4)) (type_ Float32))
    |}];
  (* Row two starts another group. No preceding key may contribute to its softmax. *)
  show (Tail { length = 2; groups = 2 });
  [%expect
    {|
    (Tensor ((1 0 0 0) (0.333333343 0 0 0) (0 0 0 0) (0 0 0.25 0)) (dims (4 4))
     (type_ Float32))
    |}];
  let open Expect_test_helpers_core in
  let check ~length ~groups =
    Window.check (Tail { length; groups }) ~batch:4 ~sample_groups:2 ~time:4
  in
  require_does_raise (fun () -> check ~length:2 ~groups:1);
  [%expect {| (Invalid_argument "Copy tails must reset at each sampling group") |}];
  require_does_raise (fun () -> check ~length:2 ~groups:4);
  [%expect {| (Invalid_argument "A copy tail needs at least two rows per group") |}];
  require_does_raise (fun () -> check ~length:5 ~groups:2);
  [%expect {| (Invalid_argument "Copy tail must fit in the preceding row") |}]
;;

let%expect_test "the last keys also receive the next row's gradients" =
  let ids x = Tensor.indices x |> Tensor.reshape ~dims:[: 3; 4 :] |> Value.of_tensor in
  let inputs = ids [: 8; 3; 1; 7; 5; 9; 7; 3; 7; 3; 5; 6 :] in
  let observed = ids [: 3; 1; 7; 5; 9; 7; 3; 7; 3; 5; 6; 0 :] in
  let hidden =
    Tensor.init Float32 ~dims:[: 3; 4; 2 :] ~f:(fun i ->
      Float32.of_float (Float.of_int (i.:(1) + if i.:(2) = 0 then 1 else i.:(0) + 2)))
    |> Value.of_tensor
  in
  let head = create ~width:2 ~depth:2 ~seed:35 in
  let%fox score
    ~(literal : (bool[@static]))
    ~(second_only : (bool[@static]))
    (hidden : (Value.t[@shape [ 3; 4; 2 ]]))
    : (Value.t[@shape []])
    =
    let at p ~index =
      Value.reshape p ~dims:[: 12 :]
      |> Value.slice ~dim:0 ~start:index ~stop:(index + 1)
      |> Value.reshape ~dims:[::]
    in
    let ~ending, ~next =
      match literal with
      | false ->
        let p =
          (probability ~window:(Tail { length = 2; groups = 1 }) ~bf16:false [@fox])
            ~inputs
            ~observed
            head
            hidden
        in
        ~ending:(at p ~index:7), ~next:(at p ~index:8)
      | true ->
        (* Build the two six-key windows explicitly. The two live queries see windows
           starting at flat indices 2 and 6. Their overlap contains the shared keys. *)
        let gather x ~dims =
          Value.reshape x ~dims
          |> Value.gather
               ~dim:1
               ~indices:
                 (Tensor.indices [: 2; 3; 4; 5; 6; 7; 6; 7; 8; 9; 10; 11 :]
                  |> Value.of_tensor)
        in
        let seq x = gather x ~dims:[: 1; 12 :] |> Value.reshape ~dims:[: 2; 6 :] in
        let hidden =
          gather hidden ~dims:[: 1; 12; 2 :] |> Value.reshape ~dims:[: 2; 6; 2 :]
        in
        let p =
          (probability ~window:Row ~bf16:false [@fox])
            ~inputs:(seq inputs)
            ~observed:(seq observed)
            head
            hidden
        in
        ~ending:(at p ~index:5), ~next:(at p ~index:8)
    in
    match second_only with
    | true -> next
    | false -> Value.add ending next
  in
  let run ~literal ~second_only =
    let ~value, ~gradient =
      Fox.jit ~result:`Host (Fox.grad_and_value (score ~literal ~second_only)) hidden
    in
    let round x = Float.round_decimal ~decimal_digits:5 x in
    let values =
      Value.to_typed_tensor_exn Float32 gradient |> Tensor.Typed.F32.to_iarray
    in
    let gradients =
      List.init 12 ~f:(fun i ->
        List.init 2 ~f:(fun j -> round (Float32.to_float (F32.box values.:((i * 2) + j)))))
    in
    print_s
      [%message
        "" ~score:(round (Value.to_float_exn value) : float) (gradients : float list list)]
  in
  run ~literal:false ~second_only:true;
  [%expect
    {|
    ((score 0.34521)
     (gradients
      ((0 0) (0 0) (0 0) (0 0) (0 0) (0 0) (-0.0051 0.00306) (0.00806 -0.00537)
       (-0.00986 0.00247) (0 0) (0 0) (0 0))))
    |}];
  run ~literal:false ~second_only:false;
  [%expect
    {|
    ((score 0.68184)
     (gradients
      ((0 0) (0 0) (-0.00139 0.00104) (0.00213 -0.0017) (-0.00223 0.00074)
       (-0.00157 0.00078) (-0.00274 0.00164) (0.00596 -0.00397)
       (-0.00986 0.00247) (0 0) (0 0) (0 0))))
    |}];
  run ~literal:true ~second_only:false;
  [%expect
    {|
    ((score 0.68184)
     (gradients
      ((0 0) (0 0) (-0.00139 0.00104) (0.00213 -0.0017) (-0.00223 0.00074)
       (-0.00157 0.00078) (-0.00274 0.00164) (0.00596 -0.00397)
       (-0.00986 0.00247) (0 0) (0 0) (0 0))))
    |}]
;;

let%expect_test "the copy posterior saturates on unbounded Float32 logits" =
  let labels =
    Tensor.indices [: 0 :] |> Tensor.reshape ~dims:[: 1; 1; 1 :] |> Value.of_tensor
  in
  let weights =
    Tensor.Typed.F32.create ~dims:[: 1; 1; 1 :] #1.s |> Value.of_typed_tensor
  in
  let%fox loss
    ~(probability : (Value.t[@shape [ 1; 1 ]]))
    (logits : (Value.t[@shape [ 1; 1; 3 ]]))
    : (Value.t[@shape []])
    =
    (joint_loss ~online:false [@fox]) ~probability ~labels ~weights logits
  in
  let run = Fox.jit ~result:`Host (Fox.grad_and_value loss) in
  let show ~gate ~mass =
    let probability =
      Tensor.Typed.F32.create ~dims:[: 1; 1 :] (F32.unbox mass) |> Value.of_typed_tensor
    in
    let logits =
      Tensor.of_list Float32 [ 0.s; 0.s; gate ]
      |> Tensor.reshape ~dims:[: 1; 1; 3 :]
      |> Value.of_tensor
    in
    let ~value, ~gradient:(~probability, logits) = run ~probability logits in
    let loss = Float.round_decimal (Value.to_float_exn value) ~decimal_digits:5 in
    let pointer =
      Tensor.get_exn Float32 (Value.to_tensor_exn probability) [: 0; 0 :]
      |> Float32.to_float
    in
    print_s [%message (loss : float) (pointer : float) (logits : Value.t)]
  in
  (* The gate dominates. Its probability is one and the score is -log(1/4). This gap also
     rounds away an unshifted log(1/4) correction in Float32. *)
  show ~gate:1e8s ~mass:0.25s;
  [%expect
    {|
    ((loss 1.38629) (pointer -4)
     (logits (Tensor (((0 0 0))) (dims (1 1 3)) (type_ Float32))))
    |}];
  show ~gate:(-1000.s) ~mass:0.25s;
  [%expect
    {|
    ((loss 0.69315) (pointer -0)
     (logits (Tensor (((-0.5 0.5 0))) (dims (1 1 3)) (type_ Float32))))
    |}];
  (* No matching input. The classifier predicts this label, but the one-sided derivative
     at zero copy mass is still -exp(gate) when that fits Float32. *)
  show ~gate:(Float32.of_float (Float.log 2.)) ~mass:0.s;
  [%expect
    {|
    ((loss 1.38629) (pointer -2)
     (logits (Tensor (((-0.75 0.25 0.5))) (dims (1 1 3)) (type_ Float32))))
    |}];
  show ~gate:1000.s ~mass:0.s;
  [%expect
    {|
    ((loss 1000) (pointer -0)
     (logits (Tensor (((-1 0 1))) (dims (1 1 3)) (type_ Float32))))
    |}]
;;
