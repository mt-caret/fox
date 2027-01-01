open! Core
open! Ox
open! Fox_core

let tokens ids =
  Value.of_tensor (Tensor.of_list2_exn Int64 [ List.map ids ~f:Int64.of_int ])
;;

let with_weights ?client model ~f =
  let owners = ref [] in
  let upload tensor =
    let value = Fox_jit.device_put ?client tensor in
    owners := value :: !owners;
    value
  in
  Exn.protect
    ~f:(fun () ->
      Model.tree_of_t model |> Value_tree.map ~f:upload |> Model.t_of_tree |> f)
    ~finally:(fun () -> List.iter !owners ~f:Fox_jit.release)
;;

let leaves cache = Model.Cache.tree_of_t cache |> Value_tree.flatten
let donate (_model, cache, _ids) = leaves cache

let with_prediction ~output ~cache ~f =
  Exn.protect ~f ~finally:(fun () ->
    Fox_jit.release output;
    List.iter (leaves cache) ~f:Fox_jit.release)
;;

let%fox greedy (logits : (Value.t[@shape [ 1; steps; vocabulary ]]))
  : (Value.t[@shape [ 1; 1 ]])
  =
  let steps = (Value.dims logits).:(1) in
  Value.slice logits ~dim:1 ~start:(steps - 1) ~stop:steps |> Value.argmax ~dim:2
;;

let generate ?client (config : Config.t) model ~prompt ~length =
  let count = List.length prompt in
  if count = 0
     || length < 1
     || count > config.context
     || length - 1 > config.context - count
  then invalid_arg "Expected a nonempty prompt and enough cache space to generate tokens";
  let%fox start (model : Model.t) (ids : (Value.t[@shape [ 1; steps ]]))
    : (Value.t[@shape [ 1; 1 ]]) * Model.Cache.t
    =
    let ~logits, ~cache = (Model.prefill ~config [@fox]) model ids in
    (greedy [@fox]) logits, cache
  in
  let%fox step
    (model : Model.t)
    (cache : Model.Cache.t)
    (ids : (Value.t[@shape [ 1; 1 ]]))
    : (Value.t[@shape [ 1; 1 ]]) * Model.Cache.t
    =
    let ~logits, ~cache = (Model.decode ~config [@fox]) model cache ids in
    (greedy [@fox]) logits, cache
  in
  with_weights ?client model ~f:(fun model ->
    let next = Fox.jit ?client ~donate step in
    let rec loop acc (output, cache) ~remaining =
      let id, next =
        with_prediction ~output ~cache ~f:(fun () ->
          let id =
            Value.to_typed_tensor_exn Int64 output
            |> fun t -> Tensor.Typed.get t [: 0; 0 :] |> Int64.to_int_exn
          in
          let next = if remaining = 1 then None else Some (next model cache output) in
          id, next)
      in
      match next with
      | None -> List.rev (id :: acc)
      | Some prediction -> loop (id :: acc) prediction ~remaining:(remaining - 1)
    in
    loop [] (Fox.jit ?client start model (tokens prompt)) ~remaining:length)
;;

(* Diagnostic only. Return every logit once with full causal attention and once by feeding
   one ground-truth token at a time. *)
let compare_logits ?client (config : Config.t) model ~ids =
  let n = List.length ids in
  if n = 0 || n > config.context then invalid_arg "Expected 1..context token IDs";
  with_weights ?client model ~f:(fun model ->
    let start = Fox.jit ?client (Model.prefill ~config) in
    let step = Fox.jit ?client ~donate (Model.decode ~config) in
    let full =
      let ~logits, ~cache = start model (tokens ids) in
      with_prediction ~output:logits ~cache ~f:(fun () -> Value.to_tensor_exn logits)
    in
    let rec loop acc (~logits, ~cache) ids =
      let row, next =
        with_prediction ~output:logits ~cache ~f:(fun () ->
          let row = Value.to_tensor_exn logits in
          match ids with
          | [] -> row, None
          | id :: rest -> row, Some (step model cache (tokens [ id ]), rest))
      in
      match next with
      | None -> Tensor.concat (Nonempty_list.of_list_exn (List.rev (row :: acc))) ~dim:1
      | Some (prediction, rest) -> loop (row :: acc) prediction rest
    in
    let cached = loop [] (start model (tokens [ List.hd_exn ids ])) (List.tl_exn ids) in
    ~full, ~cached)
;;
