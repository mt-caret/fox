open! Core
open! Ox_kernel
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

(* Local and fully partitioned inputs are also the two existing clipping modes. A mesh may
   additionally replicate individual leaves on unused axes. *)
type distribution =
  | Local
  | Disjoint
  | Mesh of Sharding.Tree.t

let%fox mask_padding ~(layout : (Sharding.t[@static])) (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  let dims = Value.dims x in
  let logical = (Sharding.global layout).dims in
  let padded = (Sharding.padded layout).dims in
  Iarray.foldi (Sharding.axes layout) ~init:x ~f:(fun dim x axis ->
    match axis with
    | None -> x
    | Some _ when logical.:(dim) = padded.:(dim) -> x
    | Some axis ->
      let width = dims.:(dim) in
      let rank = Fox.Parallel.Group.axis_index ~axis () in
      let first = Value.mul rank (Value.of_i64 (I64.of_int width)) in
      let remaining = Value.sub (Value.of_i64 (I64.of_int logical.:(dim))) first in
      let columns = Value.indices (Iarray.init width ~f:Fn.id) in
      let mask = Value.lt columns (expand ~like:columns remaining) in
      let mask =
        Value.reshape
          mask
          ~dims:(Iarray.mapi dims ~f:(fun i n -> if i = dim then n else 1))
        |> Value.broadcast ~dims
      in
      Value.select ~mask ~on_true:x ~on_false:(expand ~like:x (Value.scalar_like x 0.)))
;;

(* The sum counts a replicated leaf only on the owner chosen by [Sharding.is_primary].
   This avoids dividing by a replication factor, and every leaf shares one scalar psum. *)
let%fox contribution ~(layout : (Sharding.t[@static])) (sum : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  Iarray.fold (Sharding.replicated_axes layout) ~init:sum ~f:(fun sum axis ->
    let rank = Fox.Parallel.Group.axis_index ~axis () in
    Value.select
      ~mask:(Value.eq rank (Value.of_i64 #0L))
      ~on_true:sum
      ~on_false:(Value.scalar_like sum 0.))
;;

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

module Shard = struct
  let length dims = Iarray.fold dims ~init:1 ~f:( * )

  let width ~replicas dims =
    Int.round_up (length dims) ~to_multiple_of:replicas / replicas
  ;;

  (* Split in row-major order. A leaf may be scalar, smaller than the replica count or
     unevenly divisible, so the final slots can be padding. *)
  let%fox part
    ~(width : (int[@static]))
    ~(mean : (bool[@static]))
    (x : (Value.t[@shape dims]))
    : (Value.t[@shape [ width ]])
    =
    let replicas = Fox.Parallel.axis_size () in
    let size = length (Value.dims x) in
    let flat = Value.reshape x ~dims:[: size :] in
    let padded =
      match (width * replicas) - size with
      | 0 -> flat
      | n ->
        let zeros = Tensor.zeros_of_shape { dims = [: n :]; type_ = Value.type_ x } in
        Value.concat [ flat; Value.of_tensor zeros ] ~dim:0
    in
    let rows = Value.reshape padded ~dims:[: replicas; width :] in
    match mean with
    | false -> Value.gather rows ~dim:0 ~indices:(Fox.Parallel.axis_index ())
    | true ->
      let type_ = Type.Packed.float_exn (Value.type_ x) in
      let n = Value.of_float ~type_ (Float.of_int replicas) in
      let sum = Fox.Parallel.psum_scatter rows in
      Value.div sum (expand ~like:sum n)
  ;;

  let%fox gather ~(like : (Value.t[@shape dims])) (part : (Value.t[@shape [ width ]]))
    : (Value.t[@shape dims])
    =
    let dims = Value.dims like in
    let replicas = Fox.Parallel.axis_size () in
    let width = width ~replicas dims in
    let flat =
      Value.reshape (Fox.Parallel.all_gather part) ~dims:[: replicas * width :]
    in
    Value.slice flat ~dim:0 ~start:0 ~stop:(length dims) |> Value.reshape ~dims
  ;;

  let host_part ~replica ~replicas value =
    let tensor = Value.to_tensor_exn value in
    let size = Tensor.length tensor in
    let width = width ~replicas (Tensor.dims tensor) in
    let pos = Int.min size (replica * width) in
    let len = Int.min width (size - pos) in
    let flat = Tensor.reshape tensor ~dims:[: size :] in
    let part = Tensor.sub_left flat ~pos ~len in
    let padded =
      if len = width
      then part
      else (
        let zeros =
          Tensor.zeros_of_shape { dims = [: width - len :]; type_ = Value.type_ value }
        in
        Tensor.concat [ part; zeros ] ~dim:0)
    in
    Value.of_tensor padded
  ;;

  let%fox collect ~(replicas : (int[@static])) (x : (Value.t[@shape [ width ]]))
    : (Value.t[@shape [ replicas; width ]])
    =
    Fox.Parallel.all_gather x
  ;;

  (* Read one leaf at a time. A local client can assemble the pieces entirely on the host.
     With multiple processes, all workers participate in every collective, even if an
     earlier copy to the coordinator's host failed. *)
  let reader ~client =
    let replicas = Openxla.Client.device_count client in
    if replicas = Openxla.Client.local_device_count client
    then
      fun shards ->
      List.map shards ~f:Value.to_tensor_exn
      |> Nonempty_list.of_list_exn
      |> Tensor.concat ~dim:0
      |> Or_error.return
      |> Option.some
    else (
      let run = Fox.pmap ~client (collect ~replicas) in
      fun shards ->
        let outputs = run (Iarray.of_list shards) in
        Exn.protect
          ~finally:(fun () -> Iarray.iter outputs ~f:Fox_jit.release)
          ~f:(fun () ->
            if Openxla.Client.process_index client = 0
            then Some (Or_error.try_with (fun () -> Value.to_tensor_exn outputs.:(0)))
            else None))
  ;;

  let restore ~replicas ~like tensor =
    let dims = Value.dims like in
    let size = length dims in
    let padded = replicas * width ~replicas dims in
    Tensor.reshape tensor ~dims:[: padded :]
    |> Tensor.sub_left ~pos:0 ~len:size
    |> Tensor.reshape ~dims
    |> Value.of_tensor
  ;;
end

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

  let%fox initialize
    ~(sharded : (bool[@static]))
    (params : (Params.t[@fox.spec params_spec]))
    : (State.t[@fox.spec state_spec])
    =
    let _, type_, _ = flatten params in
    let zero = Value.of_float ~type_ 0. in
    let init_moment () =
      Params.tree_of_t params
      |> Value_tree.map ~f:(fun w ->
        let dims = Value.dims w in
        let dims =
          if sharded
          then [: Shard.width ~replicas:(Fox.Parallel.axis_size ()) dims :]
          else dims
        in
        Value.broadcast zero ~dims)
      |> Params.t_of_tree
    in
    ~params, ~first_moment:(init_moment ()), ~second_moment:(init_moment ())
  ;;

  let%fox init_on_device (params : (Params.t[@fox.spec params_spec]))
    : (State.t[@fox.spec state_spec])
    =
    (initialize ~sharded:false [@fox]) params
  ;;

  let gradient_layouts ~def tree =
    Sharding.Tree.check_local tree def;
    let layouts =
      List.map (Sharding.Tree.leaves tree) ~f:(fun (~path:_, ~layout) -> layout)
    in
    let mesh = Sharding.mesh (List.hd_exn layouts) in
    Sharding.Tree.check_mesh tree ~mesh;
    if Mesh.replicas mesh <> Fox.Parallel.axis_size ()
    then invalid_arg "Fox_optim: mesh and replica count differ";
    layouts
  ;;

  let%fox average_sharded_gradients
    ~(layout : (Sharding.Tree.t[@static]))
    (gradients : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    let def, type_, values = flatten gradients in
    let count = Value.of_float ~type_ (Float.of_int (Fox.Parallel.axis_size ())) in
    let layouts = gradient_layouts ~def layout in
    List.map2_exn layouts values ~f:(fun layout gradient ->
      (* Distinct shards have independent coordinates. Only copies share a gradient. *)
      let sum =
        Iarray.fold (Sharding.replicated_axes layout) ~init:gradient ~f:(fun g axis ->
          Fox.Parallel.Group.psum ~axis g)
      in
      Value.div sum (expand ~like:sum count))
    |> unflatten def
  ;;

  let%fox clip
    ~(distribution : (distribution[@static]))
    ~(max_norm : (float[@static]))
    (gradients : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    let def, type_, leaves = flatten gradients in
    let layouts =
      match distribution with
      | Local | Disjoint -> None
      | Mesh tree -> Some (gradient_layouts ~def tree)
    in
    let map_layouts values ~f =
      match layouts with
      | None -> values
      | Some layouts -> List.map2_exn layouts values ~f
    in
    let mask values = map_layouts values ~f:(fun layout -> mask_padding ~layout [@fox]) in
    let leaves = mask leaves in
    let max_norm = positive ~type_ ~name:"max_norm" max_norm in
    let zero = Value.of_float ~type_ 0. in
    let one = Value.of_float ~type_ 1. in
    let nonzero x = Value.select ~mask:(Value.eq zero x) ~on_true:one ~on_false:x in
    (* Dividing the threshold by a large gradient can underflow even if the final clipped
       values are normal. Rescale the normalized gradients instead. *)
    let scale =
      List.fold leaves ~init:zero ~f:(fun scale -> (update_scale [@fox]) ~scale)
      |> (fun scale ->
           match distribution with
           | Local -> scale
           | Disjoint | Mesh _ -> Value.max (Fox.Parallel.all_gather scale))
      |> nonzero
    in
    let normalized = List.map leaves ~f:((normalize [@fox]) ~scale) in
    let norm =
      List.map normalized ~f:(squared_norm [@fox])
      |> map_layouts ~f:(fun layout -> contribution ~layout [@fox])
      |> List.reduce_exn ~f:Value.add
      |> (fun sum ->
           match distribution with
           | Local -> sum
           | Disjoint | Mesh _ -> Fox.Parallel.psum sum)
      |> Value.sqrt
    in
    let limit = Value.div max_norm (nonzero norm) in
    (* Keep the original gradients when scale <= limit, including equality where
       normalizing could lose small components. A NaN limit fails the equality check and
       propagates through every clipped leaf. *)
    let within_limit = Value.eq (Value.maximum scale limit) limit in
    List.map2_exn normalized leaves ~f:(fun normalized ->
      (clip_gradient [@fox]) ~within_limit ~limit ~normalized)
    |> mask
    |> unflatten def
  ;;

  let%fox clip_by_global_norm
    ~(max_norm : (float[@static]))
    (gradients : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    (clip ~distribution:Local ~max_norm [@fox]) gradients
  ;;

  let%fox clip_shards_by_global_norm
    ~(layout : (Sharding.Tree.t[@static]))
    ~(max_norm : (float[@static]))
    (gradients : (Params.t[@fox.spec params_spec]))
    : (Params.t[@fox.spec params_spec])
    =
    (clip ~distribution:(Mesh layout) ~max_norm [@fox]) gradients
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

  let%fox update
    ~(sharded : (bool[@static]))
    ?(max_norm : (float option[@static]))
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
    let moment_def, gradients =
      let values = matching_leaves def gradients in
      if not sharded
      then def, values
      else (
        let replicas = Fox.Parallel.axis_size () in
        let local =
          Params.tree_of_t gradients
          |> Value_tree.map ~f:(fun x ->
            let width = Shard.width ~replicas (Value.dims x) in
            (Shard.part ~width ~mean:true [@fox]) x)
          |> Params.t_of_tree
        in
        let local =
          match max_norm with
          | None -> local
          | Some max_norm -> (clip ~distribution:Disjoint ~max_norm [@fox]) local
        in
        let def, _, values = flatten local in
        def, values)
    in
    let scalar x = Value.of_float ~type_ x in
    let moment old beta ~square =
      let decay = scalar beta in
      let gain = scalar (1. -. beta) in
      let update = (update_moment ~square [@fox]) ~decay ~gain in
      List.map2_exn (matching_leaves moment_def old) gradients ~f:(fun moment ->
        update ~moment)
    in
    let m = moment m B.beta1 ~square:false in
    let v = moment v B.beta2 ~square:true in
    let update = (adamw_leaf [@fox]) ~learning_rate ~correct_m ~correct_v ~epsilon in
    let weights =
      List.map3_exn weights m v ~f:(fun w first_moment second_moment ->
        let decay = if decay_if (Value.shape w) then decay else None in
        let update = update ?decay ~first_moment ~second_moment in
        match sharded with
        | false -> update w
        | true ->
          let width = Shard.width ~replicas:(Fox.Parallel.axis_size ()) (Value.dims w) in
          (Shard.part ~width ~mean:false [@fox]) w
          |> update
          |> (Shard.gather [@fox]) ~like:w)
    in
    ( ~params:(unflatten def weights)
    , ~first_moment:(unflatten moment_def m)
    , ~second_moment:(unflatten moment_def v) )
  ;;

  let%fox adamw
    ?(decay_if : ((Shape.t -> bool) option[@static]))
    ?(eps : (float option[@static]))
    ~(weight_decay : (float[@static]))
    (() : (unit[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    ~(gradients : (Params.t[@fox.spec params_spec]))
    (state : (State.t[@fox.spec state_spec]))
    : (State.t[@fox.spec state_spec])
    =
    (update ~sharded:false ?decay_if ?eps ~weight_decay () [@fox])
      ~learning_rate
      ~corrections
      ~gradients
      state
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

  module Sharded = struct
    let%fox init_on_device (params : (Params.t[@fox.spec params_spec]))
      : (State.t[@fox.spec state_spec])
      =
      (initialize ~sharded:true [@fox]) params
    ;;

    let of_state ~replica ~replicas ((~params, ~first_moment, ~second_moment) : State.t) =
      if replica < 0 || replica >= replicas
      then invalid_arg "Fox_optim.Sharded.of_state: expected 0 <= replica < replicas";
      let def, _, _ = flatten params in
      let split moments =
        ignore (matching_leaves def moments : Value.t list);
        Params.tree_of_t moments
        |> Value_tree.map ~f:(Shard.host_part ~replica ~replicas)
        |> Params.t_of_tree
      in
      ~params, ~first_moment:(split first_moment), ~second_moment:(split second_moment)
    ;;

    let gather ~client =
      let read = Shard.reader ~client in
      fun (states : State.t iarray) ->
        if Iarray.length states <> Openxla.Client.local_device_count client
        then invalid_arg "Fox_optim.Sharded.gather: expected one state per local device";
        (* Local assembly skips pmap. Reading shards in the wrong order can move padding
           into the middle of a checkpoint. *)
        Iarray.iteri states ~f:(fun device state ->
          State.tree_of_t state
          |> Value_tree.flatten
          |> List.iter ~f:(Fox_jit.Private.check_placement ~client ~device));
        let collect get =
          Iarray.to_list states
          |> List.map ~f:(fun state ->
            get state |> Params.tree_of_t |> Value_tree.flatten)
          |> List.transpose_exn
          |> List.map ~f:read
          |> Option.all
        in
        let first = collect (fun (~first_moment, ..) -> first_moment) in
        let second = collect (fun (~second_moment, ..) -> second_moment) in
        Option.map2 first second ~f:(fun first second ->
          let params =
            Params.tree_of_t (State.params states.:(0))
            |> Value_tree.map ~f:(fun x -> Value.of_tensor (Value.to_tensor_exn x))
            |> Params.t_of_tree
          in
          let def, _, weights = flatten params in
          let replicas = Openxla.Client.device_count client in
          let restore parts =
            List.map2_exn weights parts ~f:(fun like part ->
              Shard.restore ~replicas ~like (Or_error.ok_exn part))
            |> unflatten def
          in
          ~params, ~first_moment:(restore first), ~second_moment:(restore second))
    ;;

    let%fox adamw
      ?(max_norm : (float option[@static]))
      ?(decay_if : ((Shape.t -> bool) option[@static]))
      ?(eps : (float option[@static]))
      ~(weight_decay : (float[@static]))
      (() : (unit[@static]))
      ~(learning_rate : (Value.t[@shape []]))
      ~(corrections :
          first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
      ~(gradients : (Params.t[@fox.spec params_spec]))
      (state : (State.t[@fox.spec state_spec]))
      : (State.t[@fox.spec state_spec])
      =
      (update ~sharded:true ?max_norm ?decay_if ?eps ~weight_decay () [@fox])
        ~learning_rate
        ~corrections
        ~gradients
        state
    ;;
  end
end

module Default_betas = struct
  let beta1 = 0.9
  let beta2 = 0.999
end

module Make (Params : Treeable.S) = Make_with_betas (Params) (Default_betas)

module Muon = struct
  (* Five-stage Polar Express, from modded-nanogpt record 38.
     https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-09-29_PolarExpress/0e3f0af5-ad08-47a6-813d-0c709b50d422.txt#L376-L416 *)
  type map =
    { linear : float
    ; cubic : float
    ; quintic : float
    }

  let maps =
    [: { linear = 8.156554524902461
       ; cubic = -22.48329292557795
       ; quintic = 15.878769915207462
       }
     ; { linear = 4.042929935166739
       ; cubic = -2.808917465908714
       ; quintic = 0.5000178451051316
       }
     ; { linear = 3.8916678022926607
       ; cubic = -2.772484153217685
       ; quintic = 0.5060648178503393
       }
     ; { linear = 3.285753657755655
       ; cubic = -2.3681294933425376
       ; quintic = 0.46449024233003106
       }
     ; { linear = 2.3465413258596377
       ; cubic = -1.7097828382687081
       ; quintic = 0.42323551169305323
       }
    :]
  ;;

  let%fox polynomial
    ({ linear; cubic; quintic } : (map[@static]))
    (x : (Value.t[@shape [ matrices; rows; columns ]]))
    : (Value.t[@shape [ matrices; rows; columns ]])
    =
    (* Keep each product in Float32 through the multiply-add, then round to Bfloat16 once
       before feeding the next matrix product. *)
    let gram = Value.matmul x (Value.transpose x) in
    let square = Value.matmul ~out_type:(T Float32) gram gram in
    let correction =
      Value.add (Value.scale (Value.cast gram Float32) cubic) (Value.scale square quintic)
    in
    let product = Value.matmul ~out_type:(T Float32) (Value.cast correction Bfloat16) x in
    Value.cast (Value.add (Value.scale (Value.cast x Float32) linear) product) Bfloat16
  ;;

  let%fox polar_express (x : (Value.t[@shape [ matrices; rows; columns ]]))
    : (Value.t[@shape [ matrices; rows; columns ]])
    =
    let dims = Value.dims x in
    let orient x = if dims.:(1) > dims.:(2) then Value.transpose x else x in
    let x = orient x in
    let norm =
      Value.mul x x |> Value.sum ~dims:(`Just [ 1; 2 ]) ~keep_dims:true |> Value.sqrt
    in
    let margin =
      Value.add
        (Value.scale norm 1.02)
        (Value.broadcast (Value.scalar_like norm 1e-6) ~dims:(Value.dims norm))
    in
    let x = Value.div x (Value.broadcast margin ~dims:(Value.dims x)) in
    let x =
      Iarray.fold maps ~init:(Value.cast x Bfloat16) ~f:(fun x map ->
        (polynomial map [@fox]) x)
    in
    Value.cast (orient x) Float32
  ;;

  type orthogonalization =
    | Polar_express
    | Newton_schulz

  let%fox rounded_norm (x : (Value.t[@shape [ matrices; rows; columns ]]))
    : (Value.t[@shape [ matrices; 1; 1 ]])
    =
    let x = Value.cast x Float32 in
    Value.mul x x
    |> Value.sum ~dims:(`Just [ 1; 2 ]) ~keep_dims:true
    |> Value.sqrt
    |> fun x -> Value.cast x Bfloat16
  ;;

  (* The optimization track uses twelve Newton–Schulz iterations with conservative
     coefficients, even when a shorter polynomial would give higher throughput. *)
  let%fox newton_schulz (x : (Value.t[@shape [ matrices; rows; columns ]]))
    : (Value.t[@shape [ matrices; rows; columns ]])
    =
    let dims = Value.dims x in
    let orient x = if dims.:(1) > dims.:(2) then Value.transpose x else x in
    let x = orient (Value.cast x Bfloat16) in
    let norm = (rounded_norm [@fox]) x in
    let eps = Value.broadcast (Value.scalar_like norm 1e-7) ~dims:(Value.dims norm) in
    let x = Value.div x (Value.broadcast (Value.add norm eps) ~dims:(Value.dims x)) in
    let x =
      Fn.apply_n_times
        ~n:12
        (fun x ->
          let gram = Value.matmul x (Value.transpose x) in
          let b =
            Value.add (Value.scale gram (-1.5)) (Value.matmul (Value.scale gram 0.5) gram)
          in
          Value.add (Value.scale x 2.) (Value.matmul b x))
        x
    in
    Value.cast (orient x) Float32
  ;;

  let require_float32 x =
    if not (Type.Packed.equal (Value.type_ x) (T Float32))
    then invalid_arg "Fox_optim.Muon: expected Float32 inputs"
  ;;

  let%fox direction
    ~(orthogonalization : (orthogonalization[@static]))
    ~(momentum : (float[@static]))
    ~(velocity : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(gradients : (Value.t[@shape [ matrices; outputs; inputs ]]))
    : direction:(Value.t[@shape [ matrices; outputs; inputs ]])
      * velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
    =
    if not Float.(0. <= momentum && momentum < 1.)
    then invalid_arg "Fox_optim.Muon: momentum must be in [0, 1)";
    require_float32 velocity;
    require_float32 gradients;
    let dims = Value.dims gradients in
    let outputs = dims.:(1) in
    let inputs = dims.:(2) in
    if inputs = 0 || outputs = 0
    then invalid_arg "Fox_optim.Muon: expected nonempty matrices";
    let gain = Float.sqrt (Float.max 1. (Float.of_int outputs /. Float.of_int inputs)) in
    let step = Value.scale gradients (1. -. momentum) in
    let velocity = Value.add (Value.scale velocity momentum) step in
    let direction = Value.add (Value.scale velocity momentum) step in
    let orthogonalize =
      match orthogonalization with
      | Polar_express -> polar_express [@fox]
      | Newton_schulz -> newton_schulz [@fox]
    in
    ~direction:(Value.scale (orthogonalize direction) gain), ~velocity
  ;;

  let%fox apply
    ~(weight_decay : (float[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(weights : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(direction : (Value.t[@shape [ matrices; outputs; inputs ]]))
    : (Value.t[@shape [ matrices; outputs; inputs ]])
    =
    if not (Float.is_finite weight_decay && Float.(weight_decay >= 0.))
    then invalid_arg "Fox_optim.Muon: expected finite nonnegative weight decay";
    require_float32 weights;
    require_float32 learning_rate;
    let direction = Value.add direction (Value.scale weights weight_decay) in
    Value.sub
      weights
      (Value.mul (Value.broadcast learning_rate ~dims:(Value.dims weights)) direction)
  ;;

  let%fox update
    ~(momentum : (float[@static]))
    ~(weight_decay : (float[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(weights : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(velocity : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(gradients : (Value.t[@shape [ matrices; outputs; inputs ]]))
    : weights:(Value.t[@shape [ matrices; outputs; inputs ]])
      * velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
    =
    let ~direction, ~velocity =
      (direction ~orthogonalization:Polar_express ~momentum [@fox]) ~velocity ~gradients
    in
    let weights = (apply ~weight_decay [@fox]) ~learning_rate ~weights ~direction in
    ~weights, ~velocity
  ;;

  (* NorMuon, modded-nanogpt optimization track, record 10.
     https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization/results/20260503_normuon/e0d0185f-ccb8-426d-8265-a4e762ec69f6.txt#L218-L234 *)
  let%fox normuon
    ~(orthogonalization : (orthogonalization[@static]))
    ~(momentum : (float[@static]))
    ~(beta2 : (float[@static]))
    ~(weight_decay : (float[@static]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(weights : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(velocity : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(gradients : (Value.t[@shape [ matrices; outputs; inputs ]]))
    ~(second_moment : (Value.t[@shape [ matrices; neurons ]]))
    : weights:(Value.t[@shape [ matrices; outputs; inputs ]])
      * velocity:(Value.t[@shape [ matrices; outputs; inputs ]])
      * second_moment:(Value.t[@shape [ matrices; neurons ]])
    =
    let ~direction, ~velocity =
      (direction ~orthogonalization ~momentum [@fox]) ~velocity ~gradients
    in
    if not Float.(0. <= beta2 && beta2 < 1.)
    then invalid_arg "Fox_optim.Muon.normuon: beta2 must be in [0, 1)";
    let dims = Value.dims direction in
    let state_dims = Value.dims second_moment in
    if state_dims.:(1) <> Int.max dims.:(1) dims.:(2)
    then invalid_arg "Fox_optim.Muon.normuon: expected one moment per neuron";
    require_float32 second_moment;
    let direction = Value.cast direction Bfloat16 in
    let norm = rounded_norm [@fox] in
    let before = norm direction in
    let axis = if dims.:(1) >= dims.:(2) then 2 else 1 in
    let mean_square =
      Value.mul direction direction
      |> Value.mean ~dims:(`Just [ axis ]) ~keep_dims:true
      |> fun x -> Value.cast x Float32
    in
    let second_moment =
      Value.add
        (Value.scale second_moment beta2)
        (Value.scale (Value.reshape mean_square ~dims:state_dims) (1. -. beta2))
    in
    let clamp x =
      Value.maximum x (Value.broadcast (Value.scalar_like x 1e-10) ~dims:(Value.dims x))
    in
    let scale =
      Value.div
        (Value.broadcast (Value.scalar_like second_moment 1.) ~dims:state_dims)
        (Value.sqrt (clamp second_moment))
      |> fun x -> Value.cast x Bfloat16 |> Value.reshape ~dims:(Value.dims mean_square)
    in
    let direction = Value.mul direction (Value.broadcast scale ~dims) in
    let restore = Value.div before (clamp (norm direction)) in
    let direction = Value.mul direction (Value.broadcast restore ~dims) in
    let weights =
      (apply ~weight_decay [@fox])
        ~learning_rate
        ~weights
        ~direction:(Value.cast direction Float32)
    in
    ~weights, ~velocity, ~second_moment
  ;;
end
