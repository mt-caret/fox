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

let%fox mass
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(observed : (Value.t[@shape [ batch; time ]]))
  (scores : (Value.t[@shape [ batch; time; time ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let dims = Value.dims scores in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let queries x = Value.reshape x ~dims:[: batch; time; 1 :] |> Value.broadcast ~dims in
  let keys x = Value.reshape x ~dims:[: batch; 1; time :] |> Value.broadcast ~dims in
  let positions =
    Tensor.indices (Iarray.init time ~f:Fn.id)
    |> Value.of_tensor
    |> Value.broadcast ~dims:(Value.dims inputs)
  in
  let starts = (Prediction.document_starts [@fox]) inputs in
  let documents = Value.cumsum (Value.cast starts Int64) ~dim:1 in
  let same_document = Value.eq (queries documents) (keys documents) in
  let future = Value.lt (queries positions) (keys positions) in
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
  let q = project ~weight:query ~gain in
  let k = project ~weight:key ~gain:ones in
  Value.matmul ~precision:`Highest ~out_type:(T Float32) q (Value.transpose k)
  |> fun scores ->
  Value.scale scores (1. /. Float.sqrt (Float.of_int depth))
  |> (mass [@fox]) ~inputs ~observed
;;

let%fox gap
  ~(online : (bool[@static]))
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
  let gate = Value.slice logits ~dim:2 ~start:(stop - 1) ~stop |> score in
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
let%fox joint_loss
  ~(online : (bool[@static]))
  ?(raw : (Value.t[@shape [ batch; time; classes ]]) option)
  ~(probability : (Value.t[@shape [ batch; time ]]))
  ~(labels : (Value.t[@shape [ batch; time; n ]]))
  ~(weights : (Value.t[@shape [ batch; time; n ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape []])
  =
  let dims = Value.dims logits in
  let cls = dims.:(2) in
  let unit_column = Iarray.set dims 2 1 in
  let column x = Value.reshape x ~dims:unit_column in
  let targets =
    Value.slice labels ~dim:2 ~start:0 ~stop:1
    |> Value.reshape ~dims:(Value.dims probability)
  in
  (* The sampled denominator may add a log weight to negative classes. The primary label
     and gate are both exact. Reading these two scores before correction leaves the dense
     adjusted logits private to the sparse loss. *)
  let diff =
    match raw with
    | None -> (gap ~online [@fox]) ~targets (Value.stop_gradient logits)
    | Some raw -> (gap ~online:true [@fox]) ~targets (Value.stop_gradient raw)
  in
  let diff = column diff in
  let probability = column probability in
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
    | None -> Value.broadcast (Value.scalar_like diff 1.) ~dims:unit_column
    | Some target -> Value.exp target
  in
  let numerator = Value.mul probability odds in
  let total = Value.add base numerator in
  let weight = Value.slice weights ~dim:2 ~start:0 ~stop:1 in
  let posterior = Value.stop_gradient (Value.div numerator total) in
  let copy = Value.mul weight posterior in
  let regular = Value.sub weight copy in
  let n = (Value.dims weights).:(2) in
  let parts : Value.t Nonempty_list.t =
    if n = 1
    then [ regular; copy ]
    else [ regular; Value.slice weights ~dim:2 ~start:1 ~stop:n; copy ]
  in
  let weights = Value.concat parts ~dim:2 in
  let gate_id = Value.broadcast (Value.of_i64 (I64.of_int (cls - 1))) ~dims:unit_column in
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
    let gate = Value.mul copy gate in
    match target with
    | None -> gate
    | Some target -> Value.add (Value.mul regular target) gate
  in
  let bonus = Value.sub (Value.mul weight (Value.log total)) correction in
  Value.sub loss (Value.mean bonus)
;;

let%expect_test "copy mass is causal and stays within the current document" =
  let mass = Fox.jit ~result:`Host mass in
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
    let probability = (mass [@fox]) ~inputs ~observed:targets scores in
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
    let probability = (mass [@fox]) ~inputs ~observed:targets scores in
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
