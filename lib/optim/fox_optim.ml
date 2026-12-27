open! Core
open! Fox_core

let default_beta1 = 0.9
let default_beta2 = 0.999

let check_beta beta =
  if not Float.(beta >= 0. && beta < 1.)
  then invalid_arg "Fox_optim: beta must be in [0, 1)"
;;

let corrections ?type_ ?(beta1 = default_beta1) ?(beta2 = default_beta2) ~step () =
  if step < 1 then invalid_arg "Fox_optim.corrections: steps start at one";
  let factor beta =
    check_beta beta;
    Value.of_float ?type_ (1. /. (1. -. (beta ** Float.of_int step)))
  in
  factor beta1, factor beta2
;;

let cosine_decay ~warmup_steps ~steps ~peak ~final ~step =
  if step < 0 || warmup_steps < 0 || warmup_steps >= steps
  then invalid_arg "Fox_optim.cosine_decay: invalid step count";
  if not (Float.is_finite peak && Float.(peak >= final && final >= 0.))
  then invalid_arg "Fox_optim.cosine_decay: expected peak >= final >= 0";
  if step >= steps - 1
  then final
  else if step < warmup_steps
  then peak *. Float.of_int (step + 1) /. Float.of_int warmup_steps
  else (
    let progress =
      Float.of_int (step - warmup_steps) /. Float.of_int (steps - 1 - warmup_steps)
    in
    final +. ((peak -. final) *. (1. +. Float.cos (Float.pi *. progress)) /. 2.))
;;

let expand like scalar = Value.broadcast scalar ~dims:(Value.dims like)

let%fox update_scale (scale : (Value.t[@shape []])) (g : (Value.t[@shape dims]))
  : (Value.t[@shape []])
  =
  Value.maximum scale (Value.max (Value.maximum g (Value.neg g)))
;;

let%fox squared_norm ~(scale : (Value.t[@shape []])) (g : (Value.t[@shape dims]))
  : (Value.t[@shape []])
  =
  let normalized = Value.div g (expand g scale) in
  Value.sum (Value.mul normalized normalized)
;;

let%fox clip_factor
  ~(max_norm : (Value.t[@shape []]))
  ~(scale : (Value.t[@shape []]))
  (sum_squares : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  let limit = Value.div max_norm scale in
  Value.div limit (Value.maximum limit (Value.sqrt sum_squares))
;;

let%fox scale_gradient ~(factor : (Value.t[@shape []])) (g : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.mul g (expand g factor)
;;

let%fox sgd_leaf
  ~(learning_rate : (Value.t[@shape []]))
  (weight : (Value.t[@shape dims]))
  (gradient : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.O.(weight - (expand weight learning_rate * gradient))
;;

let%fox update_moment
  ~(square : (bool[@static]))
  ~(decay : (Value.t[@shape []]))
  ~(gain : (Value.t[@shape []]))
  (moment : (Value.t[@shape dims]))
  (g : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let x =
    match square with
    | false -> g
    | true -> Value.mul g g
  in
  Value.O.((moment * expand moment decay) + (x * expand moment gain))
;;

let%fox adamw_leaf
  ~(learning_rate : (Value.t[@shape []]))
  ~(correct_m : (Value.t[@shape []]))
  ~(correct_v : (Value.t[@shape []]))
  ~(epsilon : (Value.t[@shape []]))
  ?(decay : (Value.t[@shape []]) option)
  (w : (Value.t[@shape dims]))
  (m : (Value.t[@shape dims]))
  (v : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let open Value.O in
  let m_hat = m * expand w correct_m in
  let v_hat = v * expand w correct_v in
  let direction = m_hat / (Value.sqrt v_hat + expand w epsilon) in
  let direction =
    match decay with
    | None -> direction
    | Some decay -> direction + (w * expand w decay)
  in
  w - (expand w learning_rate * direction)
;;

module Make (Params : Treeable.S) = struct
  module State = Treeable.Tuple2 (Params) (Treeable.Tuple2 (Params) (Params))

  let flatten params =
    let tree = Params.tree_of_t params in
    let values = Value_tree.flatten tree in
    let type_ = Value.type_ (List.hd_exn values) in
    if Type.Packed.equal type_ (T Bfloat16)
    then
      invalid_arg
        "Fox_optim: keep master parameters in Float32 and cast inside the forward pass";
    if not (List.for_all values ~f:(fun v -> Type.Packed.equal (Value.type_ v) type_))
    then invalid_arg "Fox_optim: mixed parameter types";
    Value_tree.to_def tree, Type.Packed.float_exn type_, values
  ;;

  let unflatten def leaves = Params.t_of_tree (Value_tree.unflatten leaves ~def)

  let matching_leaves def values =
    let tree = Params.tree_of_t values in
    if not ([%compare.equal: Value_tree.Def.t] def (Value_tree.to_def tree))
    then invalid_arg "Fox_optim: parameter and update trees differ";
    Value_tree.flatten tree
  ;;

  let init params =
    let def, _, weights = flatten params in
    let zeros () =
      List.map weights ~f:(fun w ->
        Tensor.zeros_of_shape (Value.shape w) |> Value.of_tensor)
      |> unflatten def
    in
    params, (zeros (), zeros ())
  ;;

  let clip_by_global_norm ~max_norm gradients =
    if not (Float.is_finite max_norm && Float.(max_norm > 0.))
    then invalid_arg "Fox_optim.clip_by_global_norm: expected a finite positive threshold";
    let def, type_, leaves = flatten gradients in
    (* Normalize by the largest magnitude before squaring, so a large finite float32
       gradient does not become infinity and produce an all-zero update. *)
    let scale =
      List.fold leaves ~init:(Value.of_float ~type_ 1.) ~f:(update_scale [@fox])
    in
    let factor =
      List.map leaves ~f:((squared_norm [@fox]) ~scale)
      |> List.reduce_exn ~f:Value.add
      |> (clip_factor [@fox]) ~max_norm:(Value.of_float ~type_ max_norm) ~scale
    in
    List.map leaves ~f:((scale_gradient [@fox]) ~factor) |> unflatten def
  ;;

  let sgd ~learning_rate ~gradients params =
    let def, _, weights = flatten params in
    let gradients = matching_leaves def gradients in
    List.map2_exn weights gradients ~f:((sgd_leaf [@fox]) ~learning_rate) |> unflatten def
  ;;

  let adamw
    ?(beta1 = default_beta1)
    ?(beta2 = default_beta2)
    ?(eps = 1e-8)
    ~weight_decay
    ~learning_rate
    ~corrections:(correct_m, correct_v)
    ~gradients
    (params, (m, v))
    =
    check_beta beta1;
    check_beta beta2;
    if not (Float.is_finite eps && Float.(eps > 0.))
    then invalid_arg "Fox_optim.adamw: expected finite positive epsilon";
    if not (Float.is_finite weight_decay && Float.(weight_decay >= 0.))
    then invalid_arg "Fox_optim.adamw: expected nonnegative finite weight decay";
    let def, type_, weights = flatten params in
    let gradients = matching_leaves def gradients in
    let scalar x = Value.of_float ~type_ x in
    let moment old beta ~square =
      let decay = scalar beta in
      let gain = scalar (1. -. beta) in
      List.map2_exn
        (matching_leaves def old)
        gradients
        ~f:((update_moment ~square [@fox]) ~decay ~gain)
    in
    let m = moment m beta1 ~square:false in
    let v = moment v beta2 ~square:true in
    let epsilon = scalar eps in
    let decay = if Float.(weight_decay = 0.) then None else Some (scalar weight_decay) in
    let update =
      (adamw_leaf [@fox]) ~learning_rate ~correct_m ~correct_v ~epsilon ?decay
    in
    let weights = List.map3_exn weights m v ~f:update in
    unflatten def weights, (unflatten def m, unflatten def v)
  ;;

  let adam ?beta1 ?beta2 ?eps ~learning_rate ~corrections ~gradients state =
    adamw ?beta1 ?beta2 ?eps ~weight_decay:0. ~learning_rate ~corrections ~gradients state
  ;;
end
