open! Core
open! Ox
open! Fox_core
module Matrices = Model.Matrices
module Auxiliary = Model.Auxiliary

module Betas = struct
  let beta1 = 0.8
  let beta2 = 0.95
end

module Adam = Fox_optim.Make_with_betas (Value) (Betas)

module Head_adam =
  Fox_optim.Make_with_betas
    (Value)
    (struct
      let beta1 = Betas.beta1
      let beta2 = Float.sqrt Betas.beta2
    end)

module Pointer_adam = Fox_optim.Make_with_betas (Copy_head) (Betas)
module Bias_adam = Fox_optim.Make_with_betas (Model.Bias) (Betas)

module Candidate_schedule = struct
  type stage =
    { start : int
    ; classes : int option
    }

  type t = int option Int.Map.t

  let stage_of_string text =
    let invalid () =
      raise_s [%message "Expected STEP,CLASSES or STEP,full" (text : string)]
    in
    let number x =
      match Int.of_string_opt x with
      | Some n -> n
      | None -> invalid ()
    in
    match String.split text ~on:',' with
    | [ start; classes ] ->
      let classes = if String.equal classes "full" then None else Some (number classes) in
      { start = number start; classes }
    | _ -> invalid ()
  ;;

  let create ~vocabulary ~schedule_steps ~sampled_classes ~sampled_updates ~stages : t =
    let stages =
      match stages, sampled_classes, sampled_updates with
      | _ :: _, None, None -> stages
      | _ :: _, _, _ ->
        invalid_arg "Use -sampled-stage without -sampled-classes or -sampled-updates"
      | [], None, (None | Some 0) -> []
      | [], Some classes, Some updates when updates > 0 && updates <= schedule_steps ->
        let first = { start = 1; classes = Some classes } in
        if updates = schedule_steps
        then [ first ]
        else [ first; { start = updates + 1; classes = None } ]
      | [], _, _ ->
        invalid_arg
          "Set both -sampled-classes and -sampled-updates within the vocabulary and \
           schedule"
    in
    List.fold stages ~init:Int.Map.empty ~f:(fun t { start; classes } ->
      (match Map.max_elt t with
       | None when start <> 1 -> invalid_arg "The first -sampled-stage must start at 1"
       | Some (previous, _) when start <= previous ->
         invalid_arg "The -sampled-stage updates must be strictly increasing"
       | None | Some _ -> ());
      if start > schedule_steps
      then
        raise_s
          [%message "Stage outside the schedule" (start : int) (schedule_steps : int)];
      Option.iter classes ~f:(fun classes ->
        if classes < 1 || classes > vocabulary
        then
          raise_s [%message "Invalid candidate count" (classes : int) (vocabulary : int)]);
      Map.add_exn t ~key:start ~data:classes)
  ;;

  let classes t ~step = Map.closest_key t `Less_or_equal_to step |> Option.bind ~f:snd
end

module Schedule = struct
  type t =
    { rate : Value.t [@shape []]
    ; correction1 : Value.t [@shape []]
    ; correction2 : Value.t [@shape []]
    ; head_rate : (Value.t option[@fox.spec Fox.Spec.option (Fox.Spec.tensor [])])
    ; head_correction2 : (Value.t option[@fox.spec Fox.Spec.option (Fox.Spec.tensor [])])
    }
  [@@deriving fox]

  let create ~step ~steps ~rate_scale ~longer_head_memory ~head_rate =
    let progress = Float.of_int (step - 1) /. Float.of_int steps in
    let eta = Float.min 1. ((1. -. progress) /. 0.7) in
    let rate = Value.of_float ~type_:Float32 (eta *. rate_scale) in
    let ~first_moment:correction1, ~second_moment:correction2 =
      Adam.corrections ~type_:Float32 ~step ()
    in
    let head_correction2 =
      match longer_head_memory with
      | false -> None
      | true ->
        let ~first_moment:_, ~second_moment =
          Head_adam.corrections ~type_:Float32 ~step ()
        in
        Some second_moment
    in
    let head_rate = Option.map head_rate ~f:(Value.of_float ~type_:Float32) in
    { rate; correction1; correction2; head_rate; head_correction2 }
  ;;
end

type optimizer =
  | Muon
  | Normuon of Fox_optim.Muon.orthogonalization

module Variance = struct
  module Narrow = struct
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; width ]]
      ; project : Value.t [@shape [ narrow_layers; width ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; compact :
        (Value.t option
        [@fox.spec
          Fox.Spec.option (Fox.Spec.tensor [ Var "compact_matrices"; Var "hidden" ])])
    ; up : Value.t [@shape [ layers; expansion ]]
    ; down : Value.t [@shape [ layers; expansion ]]
    }
  [@@deriving fox]

  let%fox create (params : Matrices.t) : t =
    let zero = Value.of_float ~type_:Float32 0. in
    let init p =
      let dims = Value.dims p in
      Value.broadcast zero ~dims:[: dims.:(0); Int.max dims.:(1) dims.:(2) :]
    in
    let narrow =
      Option.map params.narrow ~f:(fun { Matrices.Narrow.qkv; project } ->
        { Narrow.qkv = init qkv; project = init project })
    in
    { attention = init params.attention
    ; narrow
    ; compact = Option.map params.compact ~f:init
    ; up = init params.up
    ; down = init params.down
    }
  ;;
end

module Calibration = struct
  type t =
    { steps : Value.t [@shape [ layers ]]
    ; peaks : Value.t [@shape [ layers ]]
    }
  [@@deriving fox]

  let%fox create (weights : (Value.t[@shape [ layers; outputs; inputs ]])) : t =
    let layers = (Value.dims weights).:(0) in
    let fill x = Value.broadcast (Value.of_float ~type_:Float32 x) ~dims:[: layers :] in
    { steps = fill 1.; peaks = fill 0. }
  ;;

  let%fox observe (t : t) ~(peaks : (Value.t[@shape [ layers ]])) : t =
    { t with peaks = Value.maximum t.peaks peaks }
  ;;

  (* Use one independent calibration per MLP per replica. All microbatches in one
     optimizer update use the same steps and contribute to the next update's range. *)
  let%fox refresh ({ steps; peaks } : t) : t =
    let fill x = Value.broadcast (Value.scalar_like peaks x) ~dims:(Value.dims peaks) in
    let zero = fill 0. in
    let finite = Value.lt peaks (fill Float.infinity) in
    let nonnegative = Value.select ~mask:finite ~on_true:peaks ~on_false:zero in
    (* Leave 3% headroom over the preceding maximum. Keep a bounded range after extreme
       outliers and preserve the previous scale for an inactive layer. *)
    let capped = Value.minimum nonnegative (fill 1e12) in
    let proposed = Value.maximum (Value.scale capped (1.03 /. 448.)) (fill 1e-6) in
    let steps =
      Value.select ~mask:(Value.gt nonnegative zero) ~on_true:proposed ~on_false:steps
    in
    { steps; peaks = zero }
  ;;

  let%expect_test "update the step from the largest activation across microbatches" =
    let%fox record
      (t : t)
      ~(first : (Value.t[@shape [ 2 ]]))
      ~(last : (Value.t[@shape [ 2 ]]))
      : t
      =
      let t = (observe [@fox]) t ~peaks:first in
      (observe [@fox]) t ~peaks:last
    in
    let data xs = Tensor.of_list Float32 xs |> Value.of_tensor in
    let print { steps; peaks } =
      let numbers x =
        let t = Value.to_tensor_exn x in
        List.init
          (Value.dims x).:(0)
          ~f:(fun i ->
            let n = Tensor.get_exn Float32 t [: i :] in
            Float.round_significant (Float32.to_float n) ~significant_digits:5)
      in
      print_s
        [%message
          "" ~steps:(numbers steps : float list) ~peaks:(numbers peaks : float list)]
    in
    let t = { steps = data [ 1.s; 2.s ]; peaks = data [ 0.s; 0.s ] } in
    let t =
      Fox.jit
        ~result:`Host
        record
        t
        ~first:(data [ 448.s; 1.s ])
        ~last:(data [ 2.s; 224.s ])
    in
    print t;
    [%expect {| ((steps (1 2)) (peaks (448 224))) |}];
    let refresh = Fox.jit ~result:`Host refresh in
    print (refresh t);
    [%expect {| ((steps (1.03 0.515)) (peaks (0 0))) |}];
    (* Inactive and nonfinite layers retain their previous step. *)
    let steps = data [ 1.s; 2.s; 3.s; 4.s; 5.s ] in
    let peaks = data [ 448.s; 0.s; Float32.nan; Float32.infinity; 1e-8s ] in
    print (refresh { steps; peaks });
    [%expect {| ((steps (1.03 2 3 4 1E-06)) (peaks (0 0 0 0 0))) |}]
  ;;
end

(* The input embedding starts at unit standard deviation. The output projection starts at
   0.005. Parameterize a tied pair by the projection, keeping both uses in their natural
   units. *)
let embedding_scale = 200.

module State = struct
  type t =
    { params : Model.t
    ; velocity : Matrices.t
    ; variance :
        (Variance.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Variance))])
    ; first : Auxiliary.t
    ; second : Auxiliary.t
    ; gradients : Model.t
    ; calibration :
        (Calibration.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tree (module Calibration))])
    ; loss : Value.t [@shape []]
    }
  [@@deriving fox]

  let leaves x = tree_of_t x |> Value_tree.flatten
  let params t = t.params

  let%fox empty (params : Model.t) : Model.t =
    let zero = Value.of_float ~type_:Float32 0. in
    Model.tree_of_t params
    |> Value_tree.map ~f:(fun p -> Value.broadcast zero ~dims:(Value.dims p))
    |> Model.t_of_tree
  ;;

  let%fox create
    ~(optimizer : (optimizer[@static]))
    ~(lagged : (bool[@static]))
    ~(tied : (bool[@static]))
    (params : Model.t)
    : t
    =
    let params =
      match tied with
      | false -> params
      | true ->
        let auxiliary = params.auxiliary in
        let head = Value.scale auxiliary.embedding (1. /. embedding_scale) in
        let embedding = Value.scale head embedding_scale in
        { params with auxiliary = { auxiliary with head; embedding } }
    in
    let calibration =
      match lagged with
      | false -> None
      | true -> Some ((Calibration.create [@fox]) params.matrices.up)
    in
    let variance =
      match optimizer with
      | Muon -> None
      | Normuon _ -> Some ((Variance.create [@fox]) params.matrices)
    in
    let zeros = (empty [@fox]) params in
    let loss = Value.of_float ~type_:Float32 0. in
    { params
    ; velocity = zeros.matrices
    ; variance
    ; first = zeros.auxiliary
    ; second = zeros.auxiliary
    ; gradients = zeros
    ; calibration
    ; loss
    }
  ;;
end

(* The decoder bounds its Float32 logits in [-15, 15]. Subtracting the target logit
   instead of the row maximum keeps every exponential in [exp(-30), exp(30)]. The target
   contributes exactly one. This avoids a reduction over the vocabulary and never
   subtracts two nearly equal numbers after taking the logarithm. *)
let%fox relative_nll
  ~(targets : (Value.t[@shape [ batch; time ]]))
  (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time ]])
  =
  let dims = Value.dims logits in
  let indices = Value.reshape targets ~dims:(Iarray.set dims 2 1) in
  let selected = Value.take_along_axis logits ~dim:2 ~indices in
  Value.sub logits (Value.broadcast selected ~dims)
  |> Value.exp
  |> Value.sum ~dims:(`Just [ 2 ])
  |> Value.log
;;

let%fox score_model
  ~(config : (Model.Config.t[@static]))
  ?(memory : (Value.t[@shape [ batch; time; memory_width ]]) option)
  (params : Model.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : model:(Value.t[@shape []]) * nll:(Value.t[@shape [ batch; window - 1 ]])
  =
  let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  let hidden = (Model.features ~config [@fox]) ?memory params inputs in
  let logits = (Model.classify ~config [@fox]) params hidden in
  let base = (relative_nll [@fox]) ~targets logits in
  let ~model, ~nll =
    match params.auxiliary.pointer with
    | None -> ~model:(Value.mean base), ~nll:base
    | Some head ->
      let probability =
        (Copy_head.probability ~window:config.copy_window ~bf16:config.bf16 [@fox])
          ~inputs
          ~observed:targets
          head
          hidden
      in
      let bonus =
        (Copy_head.bonus_per_token ~online:false [@fox]) ~targets ~probability logits
      in
      (* Keep the same reduction order as ordinary validation. *)
      ~model:(Value.sub (Value.mean base) (Value.mean bonus)), ~nll:(Value.sub base bonus)
  in
  ~model, ~nll
;;

let%fox evaluate
  ~(config : (Model.Config.t[@static]))
  (params : Model.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  : (Value.t[@shape []])
  =
  match config.online_loss with
  | true ->
    let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
    (Model.loss ~config [@fox]) params ~inputs ~targets
  | false ->
    let ~model, ~nll:_ = (score_model ~config [@fox]) params windows in
    model
;;

let%fox evaluate_memory
  ~(config : (Model.Config.t[@static]))
  (params : Model.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  (memory : (Value.t[@shape [ 1; batch; window - 1; memory_width ]]))
  : (Value.t[@shape []])
  =
  let memory = Value.reshape memory ~dims:(Iarray.subo (Value.dims memory) ~pos:1) in
  let ~model, ~nll:_ = (score_model ~config [@fox]) ~memory params windows in
  model
;;

let%fox evaluate_details
  ~(config : (Model.Config.t[@static]))
  ~(overlap : (bool[@static]))
  (params : Model.t)
  (windows : (Value.t[@shape [ batch; window ]]))
  (suffix : (Suffix.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Suffix))]))
  : model:(Value.t[@shape []])
    * mixture:(Value.t option[@fox.spec Fox.Spec.option (Fox.Spec.tensor [])])
    * halves:(Value.t option
             [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Var "batch"; Const 2 ])])
  =
  let ~model, ~nll = (score_model ~config [@fox]) params windows in
  let mixture =
    Option.map suffix ~f:(fun history -> (Suffix.mix [@fox]) history nll |> Value.mean)
  in
  let halves =
    match overlap with
    | false -> None
    | true ->
      let shape = Value.dims nll in
      let rows = Value.reshape nll ~dims:[: shape.:(0); 2; shape.:(1) / 2 :] in
      Some (Value.mean ~dims:(`Just [ 2 ]) rows)
  in
  ~model, ~mixture, ~halves
;;

let%expect_test "a capped row with either extreme as the target" =
  let%fox relative_loss
    ~(targets : (Value.t[@shape [ batch; time ]]))
    (logits : (Value.t[@shape [ batch; time; classes ]]))
    : (Value.t[@shape []])
    =
    (relative_nll [@fox]) ~targets logits |> Value.mean
  in
  let check logits ~target =
    let logits =
      Tensor.of_list2_exn Float32 [ logits ]
      |> Tensor.reshape ~dims:[: 1; 1; List.length logits :]
      |> Value.of_tensor
    in
    let targets =
      Tensor.indices [: target :] |> Tensor.reshape ~dims:[: 1; 1 :] |> Value.of_tensor
    in
    let show value = Value.to_float_exn value |> Float.round_decimal ~decimal_digits:6 in
    let score loss = Fox.jit ~result:`Host loss ~targets logits |> show in
    let reference = score (Fox_loss.Sparse.cross_entropy ()) in
    let relative = score relative_loss in
    print_s [%message (reference : float) (relative : float)]
  in
  check [ -15.s; 15.s ] ~target:0;
  [%expect {| ((reference 30) (relative 30)) |}];
  check [ -15.s; 15.s ] ~target:1;
  [%expect {| ((reference 0) (relative 0)) |}];
  check [ 15.s; 15.s; -15.s ] ~target:1;
  [%expect {| ((reference 0.693147) (relative 0.693147)) |}]
;;

module Embedding = struct
  type t =
    { value :
        (Value.t option
        [@fox.spec
          Fox.Spec.option
            (Fox.Spec.tensor [ Var "batch"; Var "time"; Var "memory_width" ])])
    }
  [@@deriving fox]
end

module Batch = struct
  module Candidate_set = Gpt.Candidate_set

  module Selection = struct
    type t =
      { ids : Value.t [@shape [ groups; classes ]]
      ; targets : Value.t [@shape [ batch; time ]]
      }
    [@@deriving fox]
  end

  type t =
    { windows : Value.t [@shape [ batch; window ]]
    ; embedding : Embedding.t
    ; prediction :
        (Value.t option[@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Const 3 ])])
    ; log_inverse :
        (Value.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Var "groups"; Var "classes" ])])
    ; candidates :
        (Selection.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Selection))])
    }
  [@@deriving fox]

  let stack
    ~sampling
    ~seed
    ~step
    ~copy_head
    ~mtp_schedule_steps
    ~vocabulary
    ~classes
    ~groups
    ~replica
    ~replicas
    ~first_microbatch
    windows
    =
    let count = (Tensor.dims windows).:(0) in
    let prediction =
      Option.map mtp_schedule_steps ~f:(fun steps ->
        Prediction.schedule ~step ~steps ~count)
    in
    let ~candidates, ~log_inverse =
      match classes with
      | None -> ~candidates:None, ~log_inverse:None
      | Some classes ->
        let batch = (Tensor.dims windows).:(1) in
        let width = (Tensor.dims windows).:(2) in
        if groups < 1 || batch % groups <> 0
        then invalid_arg "The number of sampling groups must divide the local batch";
        let windows =
          Tensor.reshape windows ~dims:[: count * groups; batch / groups; width :]
        in
        (* Number the draws in stream order, so that regrouping the same rows into fewer
           microbatches leaves the candidate sets unchanged. *)
        let first = ((first_microbatch - 1) * groups) + 1 in
        let slices =
          Iarray.init (count * groups) ~f:(fun i ->
            let rows = Tensor.left_slice windows ~indices:[: i :] |> Value.of_tensor in
            Candidate_set.draw
              ~sampling
              ~seed
              ~reserve_last:copy_head
              ~vocabulary
              ~classes
              ~replica
              ~replicas
              ~step:(first + i)
              rows)
        in
        let stack ~dims f =
          Iarray.map slices ~f:(fun s -> Value.to_tensor_exn (f s))
          |> Tensor.stack
          |> Tensor.reshape ~dims
          |> Value.of_tensor
        in
        let dims = [: count; groups; classes :] in
        let candidates =
          { Selection.ids =
              stack ~dims (fun (~selection, ~log_inverse:_) -> selection.ids)
          ; targets =
              stack
                ~dims:[: count; batch; width - 1 :]
                (fun (~selection, ~log_inverse:_) -> selection.targets)
          }
        in
        let log_inverse =
          match sampling with
          | Rotating -> None
          | Corrected | Stratified _ ->
            Some
              (stack ~dims (fun (~selection:_, ~log_inverse) ->
                 Option.value_exn log_inverse))
        in
        ~candidates:(Some candidates), ~log_inverse
    in
    { windows = Value.of_tensor windows
    ; candidates
    ; log_inverse
    ; prediction
    ; embedding = { value = None }
    }
  ;;

  let with_embedding t embedding = { t with embedding = { value = Some embedding } }
end

let%fox accumulate
  ~(config : (Model.Config.t[@static]))
  ~(count : (int[@static]))
  ~(carry : State.t)
  ~(input : Batch.t)
  : carry:State.t * output:Embedding.t
  =
  let post_steps =
    match config.fp8_down with
    | Disabled -> None
    | Straight_through | Round_gradients _ ->
      Option.map carry.calibration ~f:(fun t -> t.steps)
  in
  let%fox objective (params : Model.t) (embedding : Embedding.t)
    : loss:(Value.t[@shape []]) * peaks:(Value.t[@shape [ layers ]])
    =
    let ~ids:inputs, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) input.windows in
    let ~classes, ~targets =
      match input.candidates with
      | None -> ~classes:None, ~targets
      | Some { ids; targets } -> ~classes:(Some ids), ~targets
    in
    let ~loss, ~peaks =
      (Model.loss_and_peaks ~config ~first_order:true [@fox])
        ?memory:embedding.value
        ?post_steps
        ?classes
        ?log_inverse:input.log_inverse
        ?prediction:input.prediction
        params
        ~inputs
        ~targets
    in
    ~loss:(Value.scale loss (1. /. Float.of_int count)), ~peaks
  in
  let one = Value.of_float ~type_:Float32 1. in
  let zero =
    Value.broadcast
      (Value.of_float ~type_:Float32 0.)
      ~dims:[: Model.Config.ordinary_count config :]
  in
  let ~value:(~loss:value, ~peaks), ~cotangent:(gradient, output) =
    (Fox.vjp objective [@fox])
      carry.params
      input.embedding
      ~cotangents:(~loss:one, ~peaks:zero)
  in
  let calibration =
    Option.map carry.calibration ~f:(fun t -> (Calibration.observe [@fox]) t ~peaks)
  in
  let tree = Model.tree_of_t gradient in
  let gradients =
    List.map2_exn
      (Value_tree.flatten (Model.tree_of_t carry.gradients))
      (Value_tree.flatten tree)
      ~f:Value.add
    |> Value_tree.unflatten ~def:(Value_tree.to_def tree)
    |> Model.t_of_tree
  in
  ~carry:{ carry with gradients; calibration; loss = Value.add carry.loss value }, ~output
;;

let%fox matrices
  ~(momentum : (float[@static]))
  ~(rate : (Value.t[@shape []]))
  ~(params : Matrices.t)
  ~(velocity : Matrices.t)
  ~(gradients : Matrices.t)
  : params:Matrices.t * velocity:Matrices.t
  =
  let step = Fox_optim.Muon.update ~momentum ~weight_decay:0.05 [@fox] in
  let learning_rate = Value.scale rate 0.025 in
  let update get =
    step
      ~weights:(get params)
      ~velocity:(get velocity)
      ~gradients:(get gradients)
      ~learning_rate
  in
  let ~weights:attention, ~velocity:attention_v = update (fun t -> t.attention) in
  let ~weights:up, ~velocity:up_v = update (fun t -> t.up) in
  let ~weights:down, ~velocity:down_v = update (fun t -> t.down) in
  let ~weights:compact, ~velocity:compact_v =
    match params.compact with
    | None -> ~weights:None, ~velocity:None
    | Some _ ->
      let ~weights, ~velocity = update (fun t -> Option.value_exn t.compact) in
      ~weights:(Some weights), ~velocity:(Some velocity)
  in
  let ~weights:narrow, ~velocity:narrow_v =
    match params.narrow with
    | None -> ~weights:None, ~velocity:None
    | Some _ ->
      let get t = Option.value_exn t.Matrices.narrow in
      let ~weights:qkv, ~velocity:qkv_v = update (fun t -> (get t).qkv) in
      let ~weights:project, ~velocity:project_v = update (fun t -> (get t).project) in
      ( ~weights:(Some { Matrices.Narrow.qkv; project })
      , ~velocity:(Some { Matrices.Narrow.qkv = qkv_v; project = project_v }) )
  in
  ( ~params:{ attention; narrow; compact; up; down }
  , ~velocity:{ attention = attention_v
              ; narrow = narrow_v
              ; compact = compact_v
              ; up = up_v
              ; down = down_v
              } )
;;

let%fox normuon
  ~(momentum : (float[@static]))
  ~(orthogonalization : (Fox_optim.Muon.orthogonalization[@static]))
  ~(rate : (Value.t[@shape []]))
  ~(params : Matrices.t)
  ~(velocity : Matrices.t)
  ~(gradients : Matrices.t)
  ~(variance : Variance.t)
  : params:Matrices.t * velocity:Matrices.t * variance:Variance.t
  =
  let step =
    Fox_optim.Muon.normuon
      ~orthogonalization
      ~momentum
      ~beta2:0.95
      ~weight_decay:0.025 [@fox]
  in
  let learning_rate = Value.scale rate 0.035 in
  let update get ~second_moment =
    step
      ~weights:(get params)
      ~velocity:(get velocity)
      ~gradients:(get gradients)
      ~second_moment
      ~learning_rate
  in
  let ~weights:attention, ~velocity:attention_v, ~second_moment:attention_s =
    update (fun t -> t.attention) ~second_moment:variance.attention
  in
  let ~weights:up, ~velocity:up_v, ~second_moment:up_s =
    update (fun t -> t.up) ~second_moment:variance.up
  in
  let ~weights:down, ~velocity:down_v, ~second_moment:down_s =
    update (fun t -> t.down) ~second_moment:variance.down
  in
  let ~weights:compact, ~velocity:compact_v, ~second_moment:compact_s =
    match variance.compact with
    | None -> ~weights:None, ~velocity:None, ~second_moment:None
    | Some second_moment ->
      let ~weights, ~velocity, ~second_moment =
        update (fun t -> Option.value_exn t.compact) ~second_moment
      in
      ( ~weights:(Some weights)
      , ~velocity:(Some velocity)
      , ~second_moment:(Some second_moment) )
  in
  let ~weights:narrow, ~velocity:narrow_v, ~second_moment:narrow_s =
    match params.narrow with
    | None -> ~weights:None, ~velocity:None, ~second_moment:None
    | Some _ ->
      let get t = Option.value_exn t.Matrices.narrow in
      let variance = Option.value_exn variance.narrow in
      let ~weights:qkv, ~velocity:qkv_v, ~second_moment:qkv_s =
        update (fun t -> (get t).qkv) ~second_moment:variance.qkv
      in
      let ~weights:project, ~velocity:project_v, ~second_moment:project_s =
        update (fun t -> (get t).project) ~second_moment:variance.project
      in
      ( ~weights:(Some { Matrices.Narrow.qkv; project })
      , ~velocity:(Some { Matrices.Narrow.qkv = qkv_v; project = project_v })
      , ~second_moment:(Some { Variance.Narrow.qkv = qkv_s; project = project_s }) )
  in
  ( ~params:{ attention; narrow; compact; up; down }
  , ~velocity:{ attention = attention_v
              ; narrow = narrow_v
              ; compact = compact_v
              ; up = up_v
              ; down = down_v
              }
  , ~variance:{ attention = attention_s
              ; narrow = narrow_s
              ; compact = compact_s
              ; up = up_s
              ; down = down_s
              } )
;;

let%fox auxiliary
  ~(record_rates : (bool[@static]))
  ~(tied : (bool[@static]))
  ~(schedule : Schedule.t)
  ~(params : Auxiliary.t)
  ~(first : Auxiliary.t)
  ~(second : Auxiliary.t)
  ~(gradients : Auxiliary.t)
  : params:Auxiliary.t * first:Auxiliary.t * second:Auxiliary.t
  =
  let ~embedding_lr, ~head_lr, ~gains_lr, ~weight_decay =
    match record_rates with
    | true -> ~embedding_lr:0.3, ~head_lr:0.003125, ~gains_lr:0.01, ~weight_decay:0.
    | false -> ~embedding_lr:0.7, ~head_lr:0.004, ~gains_lr:0.015, ~weight_decay:0.001
  in
  let step = Adam.adamw ~weight_decay ~eps:1e-10 () [@fox] in
  let corrections =
    ~first_moment:schedule.correction1, ~second_moment:schedule.correction2
  in
  let update ~peak get =
    let learning_rate = Value.scale schedule.rate peak in
    step
      ~learning_rate
      ~corrections
      ~gradients:(get gradients)
      (~params:(get params), ~first_moment:(get first), ~second_moment:(get second))
  in
  (* Only the token classifier uses the override. The copy head keeps [head_lr]. *)
  let update_head ~gradients =
    let learning_rate =
      match schedule.head_rate with
      | None -> Value.scale schedule.rate head_lr
      | Some peak -> Value.mul schedule.rate peak
    in
    let state =
      ~params:params.head, ~first_moment:first.head, ~second_moment:second.head
    in
    match schedule.head_correction2 with
    | None -> step ~learning_rate ~corrections ~gradients state
    | Some second_moment ->
      let corrections = ~first_moment:schedule.correction1, ~second_moment in
      (Head_adam.adamw ~weight_decay ~eps:1e-10 () [@fox])
        ~learning_rate
        ~corrections
        ~gradients
        state
  in
  let ~embedding, ~em, ~ev, ~head, ~hm, ~hv =
    match tied with
    | false ->
      let ~params:embedding, ~first_moment:em, ~second_moment:ev =
        update ~peak:embedding_lr (fun t -> t.embedding)
      in
      let ~params:head, ~first_moment:hm, ~second_moment:hv =
        update_head ~gradients:gradients.head
      in
      ~embedding, ~em, ~ev, ~head, ~hm, ~hv
    | true ->
      (* Differentiate E = factor * H before applying Adam. Store both moments in
         embedding units so a later independent update inherits this history. *)
      let factor = embedding_scale in
      let ~params:head, ~first_moment:hm, ~second_moment:hv =
        update_head
          ~gradients:(Value.add gradients.head (Value.scale gradients.embedding factor))
      in
      let ev =
        let units = 1. /. (factor *. factor) in
        match schedule.head_correction2 with
        | None -> Value.scale hv units
        | Some correction ->
          (* Corrections are reciprocals of 1 - beta^step. Preserve the debiased estimate
             in input units when switching back to the ordinary decay. *)
          let ratio = Value.div correction schedule.correction2 in
          let scale = Value.scale ratio units in
          Value.mul hv (Value.broadcast scale ~dims:(Value.dims hv))
      in
      ( ~embedding:(Value.scale head factor)
      , ~em:(Value.scale hm (1. /. factor))
      , ~ev
      , ~head
      , ~hm
      , ~hv )
  in
  let ~params:gains, ~first_moment:gm, ~second_moment:gv =
    update ~peak:gains_lr (fun t -> t.gains)
  in
  let ~bias, ~first_bias, ~second_bias =
    match params.bias, first.bias, second.bias, gradients.bias with
    | None, None, None, None -> ~bias:None, ~first_bias:None, ~second_bias:None
    | Some params, Some first_moment, Some second_moment, Some gradients ->
      let ~params, ~first_moment, ~second_moment =
        (Bias_adam.adamw ~weight_decay ~eps:1e-10 () [@fox])
          ~learning_rate:(Value.scale schedule.rate gains_lr)
          ~corrections
          ~gradients
          (~params, ~first_moment, ~second_moment)
      in
      ( ~bias:(Some params)
      , ~first_bias:(Some first_moment)
      , ~second_bias:(Some second_moment) )
    | _ -> invalid_arg "Mismatched projection-bias state"
  in
  let ~pointer, ~first_pointer, ~second_pointer =
    match params.pointer, first.pointer, second.pointer, gradients.pointer with
    | None, None, None, None -> ~pointer:None, ~first_pointer:None, ~second_pointer:None
    | Some params, Some first_moment, Some second_moment, Some gradients ->
      let ~params, ~first_moment, ~second_moment =
        (Pointer_adam.adamw ~weight_decay ~eps:1e-10 () [@fox])
          ~learning_rate:(Value.scale schedule.rate head_lr)
          ~corrections
          ~gradients
          (~params, ~first_moment, ~second_moment)
      in
      ( ~pointer:(Some params)
      , ~first_pointer:(Some first_moment)
      , ~second_pointer:(Some second_moment) )
    | _ -> invalid_arg "Mismatched copy-head state"
  in
  let ~token_values, ~value_m, ~value_v =
    match params.token_values with
    | None -> ~token_values:None, ~value_m:None, ~value_v:None
    | Some _ ->
      let ~params, ~first_moment, ~second_moment =
        update ~peak:(embedding_lr /. 3.) (fun t -> Option.value_exn t.token_values)
      in
      ( ~token_values:(Some params)
      , ~value_m:(Some first_moment)
      , ~value_v:(Some second_moment) )
  in
  let ~ngram_projection, ~projection_m, ~projection_v =
    match params.ngram_projection with
    | None -> ~ngram_projection:None, ~projection_m:None, ~projection_v:None
    | Some _ ->
      let ~params, ~first_moment, ~second_moment =
        update ~peak:head_lr (fun t -> Option.value_exn t.ngram_projection)
      in
      ( ~ngram_projection:(Some params)
      , ~projection_m:(Some first_moment)
      , ~projection_v:(Some second_moment) )
  in
  ( ~params:{ embedding; head; gains; token_values; bias; pointer; ngram_projection }
  , ~first:{ embedding = em
           ; head = hm
           ; gains = gm
           ; token_values = value_m
           ; bias = first_bias
           ; ngram_projection = projection_m
           ; pointer = first_pointer
           }
  , ~second:{ embedding = ev
            ; head = hv
            ; gains = gv
            ; token_values = value_v
            ; bias = second_bias
            ; ngram_projection = projection_v
            ; pointer = second_pointer
            } )
;;

let%expect_test "combine gradients before Adam and transfer both moments when untying" =
  let table x =
    Tensor.Typed.F32.create ~dims:[: 1; 1 :] (F32.unbox x) |> Value.of_typed_tensor
  in
  let pair ~embedding ~head : Auxiliary.t =
    { embedding = table embedding
    ; head = table head
    ; gains = table 0.s
    ; token_values = None
    ; ngram_projection = None
    ; pointer = None
    ; bias = None
    }
  in
  let display
    ({ embedding
     ; head
     ; gains = _
     ; pointer = _
     ; bias = _
     ; token_values = _
     ; ngram_projection = _
     } :
      Auxiliary.t)
    =
    let number x =
      let scalar = Tensor.get_exn Float32 (Value.to_tensor_exn x) [: 0; 0 :] in
      Float.round_significant (Float32.to_float scalar) ~significant_digits:5
    in
    print_s
      [%message "" ~embedding:(number embedding : float) ~head:(number head : float)]
  in
  let initial = pair ~embedding:200.s ~head:1.s in
  let zero = pair ~embedding:0.s ~head:0.s in
  let apply ~head_rate ~longer_head_memory ~step ~tied =
    let schedule =
      Schedule.create ~step ~steps:10 ~rate_scale:1. ~longer_head_memory ~head_rate
    in
    Fox.jit ~result:`Host (auxiliary ~record_rates:true ~tied) ~schedule
  in
  let update = apply ~head_rate:None ~longer_head_memory:false in
  let ~params, ~first, ~second =
    update
      ~tied:true
      ~step:1
      ~params:initial
      ~first:zero
      ~second:zero
      ~gradients:(pair ~embedding:1.s ~head:(-200.s))
  in
  display params;
  display first;
  display second;
  [%expect
    {|
    ((embedding 200) (head 1))
    ((embedding 0) (head 0))
    ((embedding 0) (head 0))
    |}];
  let ~params, ~first, ~second =
    update
      ~tied:true
      ~step:1
      ~params:initial
      ~first:zero
      ~second:zero
      ~gradients:(pair ~embedding:1.s ~head:(-100.s))
  in
  display params;
  display first;
  display second;
  [%expect
    {|
    ((embedding 199.38) (head 0.99687))
    ((embedding 0.1) (head 20))
    ((embedding 0.0125) (head 500))
    |}];
  let ~params, ~first:_, ~second:_ =
    update ~tied:false ~step:2 ~params ~first ~second ~gradients:zero
  in
  display params;
  [%expect {| ((embedding 199.18) (head 0.99489)) |}];
  let show_split ~head_rate ~longer_head_memory =
    let update = apply ~head_rate ~longer_head_memory in
    let ~params, ~first, ~second =
      update
        ~tied:true
        ~step:1
        ~params:initial
        ~first:zero
        ~second:zero
        ~gradients:(pair ~embedding:1.s ~head:(-100.s))
    in
    display params;
    display second;
    let ~params, ~first:_, ~second =
      update ~tied:false ~step:2 ~params ~first ~second ~gradients:zero
    in
    display params;
    display second
  in
  show_split ~head_rate:(Some 0.004) ~longer_head_memory:false;
  [%expect
    {|
    ((embedding 199.2) (head 0.996))
    ((embedding 0.0125) (head 500))
    ((embedding 199.01) (head 0.99345))
    ((embedding 0.011875) (head 475))
    |}];
  show_split ~head_rate:None ~longer_head_memory:true;
  [%expect
    {|
    ((embedding 199.38) (head 0.99687))
    ((embedding 0.0125) (head 253.21))
    ((embedding 199.18) (head 0.9949))
    ((embedding 0.011875) (head 246.79))
    |}];
  show_split ~head_rate:(Some 0.004) ~longer_head_memory:true;
  [%expect
    {|
    ((embedding 199.2) (head 0.996))
    ((embedding 0.0125) (head 253.21))
    ((embedding 199.01) (head 0.99347))
    ((embedding 0.011875) (head 246.79))
    |}]
;;

let%fox finish
  ~(momentum : (float[@static]))
  ~(optimizer : (optimizer[@static]))
  ~(record_rates : (bool[@static]))
  ~(tied : (bool[@static]))
  ({ params; velocity; variance; first; second; gradients; calibration; loss } : State.t)
  (schedule : Schedule.t)
  : state:State.t * loss:(Value.t[@shape []])
  =
  let gradients =
    Model.tree_of_t gradients |> Value_tree.map ~f:Fox.Parallel.pmean |> Model.t_of_tree
  in
  let ~params:matrices, ~velocity, ~variance =
    match optimizer, variance with
    | Muon, None ->
      let ~params, ~velocity =
        (matrices ~momentum [@fox])
          ~rate:schedule.rate
          ~params:params.matrices
          ~velocity
          ~gradients:gradients.matrices
      in
      ~params, ~velocity, ~variance:None
    | Normuon orthogonalization, Some variance ->
      let ~params, ~velocity, ~variance =
        (normuon ~momentum ~orthogonalization [@fox])
          ~rate:schedule.rate
          ~params:params.matrices
          ~velocity
          ~gradients:gradients.matrices
          ~variance
      in
      ~params, ~velocity, ~variance:(Some variance)
    | Muon, Some _ | Normuon _, None ->
      invalid_arg "Optimizer state does not match the selected optimizer"
  in
  let ~params:auxiliary, ~first, ~second =
    (auxiliary ~record_rates ~tied [@fox])
      ~schedule
      ~params:params.auxiliary
      ~first
      ~second
      ~gradients:gradients.auxiliary
  in
  let params = { Model.matrices; auxiliary } in
  let gradients = (State.empty [@fox]) params in
  let state =
    { State.params
    ; velocity
    ; variance
    ; first
    ; second
    ; gradients
    ; calibration = Option.map calibration ~f:(Calibration.refresh [@fox])
    ; loss = Value.of_float ~type_:Float32 0.
    }
  in
  ~state, ~loss:(Fox.Parallel.pmean loss)
;;
