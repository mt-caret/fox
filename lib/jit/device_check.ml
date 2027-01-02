open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op

type kind =
  | Indices
  | Capacity
  | Both

type t =
  { kind : kind
  ; valid : X.t
  }

let check_predicate name op =
  let shape = X.shape op in
  if not
       (Openxla.Element_type.equal (Openxla.Shape.element_type shape) Pred
        && Openxla.Shape.rank shape = 0)
  then
    raise_s
      [%message
        "Device_check requires a scalar predicate"
          (name : string)
          ~shape:(Openxla.Shape.to_string shape : string)]
;;

let indices valid =
  check_predicate "indices" valid;
  { kind = Indices; valid }
;;

let capacity ~overflow =
  check_predicate "capacity" overflow;
  { kind = Capacity; valid = X.bit_not overflow }
;;

let shape kind : Shape.t =
  let dims =
    match kind with
    | Indices | Capacity -> [::]
    | Both -> [: 2 :]
  in
  { dims; type_ = T Bool }
;;

let union ~left:a ~right:b =
  match a, b with
  | Indices, Indices -> Indices
  | Capacity, Capacity -> Capacity
  | Indices, (Capacity | Both)
  | Capacity, (Indices | Both)
  | Both, (Indices | Capacity | Both) -> Both
;;

let common ~on_true ~on_false =
  let kind = Option.map ~f:(fun t -> t.kind) in
  Option.merge (kind on_true) (kind on_false) ~f:(fun left right -> union ~left ~right)
;;

let fill kind scalar =
  match kind with
  | Indices | Capacity -> scalar
  | Both -> X.broadcast_in_dim_iarray scalar ~dims:[: 2 :] ~axes:[::]
;;

let align builder kind check =
  let yes () = X.scalar_pred builder true in
  let pair ~indices ~capacity =
    let one flag = X.reshape_iarray flag [: 1 :] in
    X.concatenate_iarray [: one indices; one capacity :] ~axis:0
  in
  match check with
  | None -> fill kind (yes ())
  | Some { kind = source; valid } ->
    (match source, kind with
     | Indices, Both -> pair ~indices:valid ~capacity:(yes ())
     | Capacity, Both -> pair ~indices:(yes ()) ~capacity:valid
     | Indices, Indices | Capacity, Capacity | Both, Both -> valid
     | Indices, Capacity | Capacity, Indices | Both, (Indices | Capacity) ->
       invalid_arg "Fox: cannot discard a device check")
;;

let all builder checks =
  List.reduce checks ~f:(fun a b ->
    let kind = union ~left:a.kind ~right:b.kind in
    let flag x = align builder kind (Some x) in
    { kind; valid = X.bit_and (flag a) (flag b) })
;;

(* Every process must either continue or raise. Checking just one rank would leave a peer
   blocked in the next collective. Count failures separately for each reason. *)
let finish builder ~replicas ~outputs ~shapes = function
  | None -> ~outputs, ~out_shapes:shapes, ~check:None
  | Some { kind; valid } ->
    let valid =
      if replicas = 1
      then valid
      else (
        let zero = fill kind (X.scalar_s64 builder #0L) in
        let one = fill kind (X.scalar_s64 builder #1L) in
        let error = X.select ~mask:valid ~on_true:zero ~on_false:one in
        X.eq (X.all_reduce_sum error) zero)
    in
    ( ~outputs:(outputs @ [ valid ])
    , ~out_shapes:(shapes @ [ shape kind ])
    , ~check:(Some kind) )
;;

let validate_exn kind tensor =
  let ~indices, ~capacity =
    match kind with
    | Indices -> ~indices:(Tensor.item_exn Bool tensor), ~capacity:true
    | Capacity -> ~indices:true, ~capacity:(Tensor.item_exn Bool tensor)
    | Both ->
      ( ~indices:(Tensor.get_exn Bool tensor [: 0 :])
      , ~capacity:(Tensor.get_exn Bool tensor [: 1 :]) )
  in
  match indices, capacity with
  | true, true -> ()
  | false, true -> invalid_arg "Fox: index out of bounds"
  | true, false -> invalid_arg "Fox: packed attention exceeded document capacity"
  | false, false ->
    invalid_arg "Fox: index out of bounds and packed attention exceeded document capacity"
;;
