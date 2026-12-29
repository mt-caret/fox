open! Core
open! Fox_core

module type Betas = sig
  val beta1 : float
  val beta2 : float
end

let narrow ~type_ x = Value.of_float ~type_ x |> Value.to_float_exn

let positive ~type_ ~name x =
  let x = narrow ~type_ x in
  if not (Float.is_finite x && Float.(x > 0.))
  then
    invalid_arg ("Fox_optim: expected positive finite " ^ name ^ " in parameter precision");
  Value.of_float ~type_ x
;;

let check_beta ~type_ beta =
  let rounded = narrow ~type_ beta in
  if not Float.(beta >= 0. && rounded < 1.)
  then invalid_arg "Fox_optim: beta must be in [0, 1) in parameter precision"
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

let expand ~like scalar = Value.broadcast scalar ~dims:(Value.dims like)

let%fox update_scale ~(scale : (Value.t[@shape []])) (g : (Value.t[@shape dims]))
  : (Value.t[@shape []])
  =
  Value.maximum scale (Value.max (Value.maximum g (Value.neg g)))
;;

let%fox normalize ~(scale : (Value.t[@shape []])) (g : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.div g (expand ~like:g scale)
;;

let%fox squared_norm (g : (Value.t[@shape dims])) : (Value.t[@shape []]) =
  Value.sum (Value.mul g g)
;;

let%fox clip_gradient
  ~(within_limit : (Value.t[@shape []]))
  ~(limit : (Value.t[@shape []]))
  ~(normalized : (Value.t[@shape dims]))
  (g : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.select
    ~mask:(expand ~like:g within_limit)
    ~on_true:g
    ~on_false:(Value.mul normalized (expand ~like:g limit))
;;

let%fox sgd_leaf
  ~(learning_rate : (Value.t[@shape []]))
  ~(gradient : (Value.t[@shape dims]))
  (weight : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  Value.O.(weight - (expand ~like:weight learning_rate * gradient))
;;

let%fox update_moment
  ~(square : (bool[@static]))
  ~(decay : (Value.t[@shape []]))
  ~(gain : (Value.t[@shape []]))
  ~(moment : (Value.t[@shape dims]))
  (g : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let x =
    match square with
    | false -> g
    | true -> Value.mul g g
  in
  Value.O.((moment * expand ~like:moment decay) + (x * expand ~like:moment gain))
;;

let%fox adamw_leaf
  ~(learning_rate : (Value.t[@shape []]))
  ~(correct_m : (Value.t[@shape []]))
  ~(correct_v : (Value.t[@shape []]))
  ~(epsilon : (Value.t[@shape []]))
  ?(decay : (Value.t[@shape []]) option)
  ~first_moment:(m : (Value.t[@shape dims]))
  ~second_moment:(v : (Value.t[@shape dims]))
  (w : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let open Value.O in
  let m_hat = m * expand ~like:w correct_m in
  let v_hat = v * expand ~like:w correct_v in
  let direction = m_hat / (Value.sqrt v_hat + expand ~like:w epsilon) in
  let direction =
    match decay with
    | None -> direction
    | Some decay -> direction + (w * expand ~like:w decay)
  in
  w - (expand ~like:w learning_rate * direction)
;;

module Make_with_betas (Params : Treeable.S) (B : Betas) = struct
  let corrections ?(type_ = Type.Precision.Float) ~step () =
    if step < 1 then invalid_arg "Fox_optim.corrections: steps start at one";
    (match type_ with
     | Bfloat16 -> invalid_arg "Fox_optim.corrections: expected Float or Float32"
     | Float | Float32 -> ());
    let factor beta =
      check_beta ~type_ beta;
      Value.of_float ~type_ (1. /. (1. -. (beta ** Float.of_int step)))
    in
    ~first_moment:(factor B.beta1), ~second_moment:(factor B.beta2)
  ;;

  module State = struct
    type t = params:Params.t * first_moment:Params.t * second_moment:Params.t

    let tree_of_t (~params, ~first_moment, ~second_moment) =
      [ "params", params; "first_moment", first_moment; "second_moment", second_moment ]
      |> String.Map.of_alist_exn
      |> Map.map ~f:Params.tree_of_t
      |> Value_tree.node
    ;;

    let t_of_tree tree =
      let get name = Value_tree.get_exn tree name |> Params.t_of_tree in
      ( ~params:(get "params")
      , ~first_moment:(get "first_moment")
      , ~second_moment:(get "second_moment") )
    ;;

    let params ((~params, ..) : t) = params
  end

  let params_spec = Fox.Spec.tree (module Params)
  let state_spec = Fox.Spec.tree (module State)

  let flatten params =
    let tree = Params.tree_of_t params in
    let values = Value_tree.flatten tree in
    let type_ =
      match values with
      | [] -> invalid_arg "Fox_optim: empty parameter tree"
      | value :: _ -> Value.type_ value
    in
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
    ~params, ~first_moment:(zeros ()), ~second_moment:(zeros ())
  ;;

  let%fox clip_by_global_norm
    ~(max_norm : (float[@static]))
    (gradients : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    let def, type_, leaves = flatten gradients in
    let max_norm = positive ~type_ ~name:"max_norm" max_norm in
    let zero = Value.of_float ~type_ 0. in
    let one = Value.of_float ~type_ 1. in
    let nonzero x = Value.select ~mask:(Value.eq zero x) ~on_true:one ~on_false:x in
    (* Dividing the threshold by a large gradient can underflow even if the final clipped
       values are normal. Rescale the normalized gradients instead. *)
    let scale =
      List.fold leaves ~init:zero ~f:(fun scale -> (update_scale [@fox]) ~scale)
      |> nonzero
    in
    let normalized = List.map leaves ~f:((normalize [@fox]) ~scale) in
    let norm =
      List.map normalized ~f:(squared_norm [@fox])
      |> List.reduce_exn ~f:Value.add
      |> Value.sqrt
    in
    let limit = Value.div max_norm (nonzero norm) in
    (* Keep the original gradients when scale <= limit, including equality where
       normalizing could lose small components. A NaN limit fails the equality check and
       propagates through every clipped leaf. *)
    let within_limit = Value.eq (Value.maximum scale limit) limit in
    List.map2_exn normalized leaves ~f:(fun normalized ->
      (clip_gradient [@fox]) ~within_limit ~limit ~normalized)
    |> unflatten def
  ;;

  let%fox sgd
    ~(learning_rate : (Value.t[@shape []]))
    ~(gradients : (Params.t[@fox.spec params_spec]))
    (params : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    let def, _, weights = flatten params in
    let gradients = matching_leaves def gradients in
    let update = (sgd_leaf [@fox]) ~learning_rate in
    List.map2_exn weights gradients ~f:(fun w gradient -> update ~gradient w)
    |> unflatten def
  ;;

  let%fox adamw
    ?(decay_if : (Shape.t -> bool[@static]) = fun _ -> true)
    ?(eps : (float[@static]) = 1e-8)
    ~(weight_decay : (float[@static]))
    (() : (unit[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~corrections:
      ((~first_moment:correct_m, ~second_moment:correct_v) :
        first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    ~(gradients : (Params.t[@fox.spec params_spec]))
    ((~params, ~first_moment:m, ~second_moment:v) : (State.t[@fox.spec state_spec]))
    : (State.t[@fox.spec state_spec])
    =
    let def, type_, weights = flatten params in
    check_beta ~type_ B.beta1;
    check_beta ~type_ B.beta2;
    let epsilon = positive ~type_ ~name:"epsilon" eps in
    let decay =
      if Float.(weight_decay = 0.)
      then None
      else Some (positive ~type_ ~name:"weight_decay" weight_decay)
    in
    let gradients = matching_leaves def gradients in
    let scalar x = Value.of_float ~type_ x in
    let moment old beta ~square =
      let decay = scalar beta in
      let gain = scalar (1. -. beta) in
      let update = (update_moment ~square [@fox]) ~decay ~gain in
      List.map2_exn (matching_leaves def old) gradients ~f:(fun moment -> update ~moment)
    in
    let m = moment m B.beta1 ~square:false in
    let v = moment v B.beta2 ~square:true in
    let update = (adamw_leaf [@fox]) ~learning_rate ~correct_m ~correct_v ~epsilon in
    let weights =
      List.map3_exn weights m v ~f:(fun w first_moment second_moment ->
        let decay = if decay_if (Value.shape w) then decay else None in
        update ?decay ~first_moment ~second_moment w)
    in
    ( ~params:(unflatten def weights)
    , ~first_moment:(unflatten def m)
    , ~second_moment:(unflatten def v) )
  ;;

  let%fox adam
    ?(eps : (float[@static]) = 1e-8)
    (() : (unit[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    ~(gradients : (Params.t[@fox.spec params_spec]))
    (state : (State.t[@fox.spec state_spec]))
    : (State.t[@fox.spec state_spec])
    =
    (adamw ~eps ~weight_decay:0. () [@fox]) ~learning_rate ~corrections ~gradients state
  ;;
end

module Default_betas = struct
  let beta1 = 0.9
  let beta2 = 0.999
end

module Make (Params : Treeable.S) = Make_with_betas (Params) (Default_betas)
