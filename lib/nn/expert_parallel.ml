open! Core
open! Fox_core

type t =
  { axis : Mesh.Axis.t
  ; experts : int
  ; capacity : int
  ; slots : int
  }

let create ~axis ~experts ~capacity =
  if experts < 1 || experts % Mesh.Axis.size axis <> 0
  then
    invalid_arg "Expert_parallel: split a positive expert count evenly across the group";
  if capacity < 1 || capacity > (Int.max_value - 1) / experts
  then invalid_arg "Expert_parallel: invalid capacity";
  { axis; experts; capacity; slots = experts * capacity }
;;

let block_spec t width =
  let ranks = Mesh.Axis.size t.axis in
  Fox.Spec.tensor
    [ Fox.Dim.const (t.experts / ranks)
    ; Fox.Dim.const (ranks * t.capacity)
    ; Fox.Dim.var width
    ]
;;

(* Sort a marker for each expert together with the assignments. Stability puts the marker
   immediately before its assignments in input order. Subtracting its position gives an
   exact integer rank without a dense assignments-by-experts indicator. *)
let%fox assign (t : (t[@static])) (indices : (Value.t[@shape [ batch; time; k ]]))
  : slots:(Value.t[@shape [ batch; time; k ]]) * dropped:(Value.t[@shape []])
  =
  let dims = Value.dims indices in
  let count =
    Iarray.fold dims ~init:1 ~f:(fun n size ->
      if size > 0 && n > (Int.max_value - t.experts) / size
      then invalid_arg "Expert_parallel: too many assignments";
      n * size)
  in
  let markers = Value.indices (Iarray.init t.experts ~f:Fn.id) in
  let ids = Value.gather markers ~dim:0 ~indices |> Value.reshape ~dims:[: count :] in
  let positions =
    Value.concat [ markers; ids ] ~dim:0 |> Value.argsort ~dim:0 |> Value.argsort ~dim:0
  in
  let starts = Value.slice positions ~dim:0 ~start:0 ~stop:t.experts in
  let positions =
    Value.slice positions ~dim:0 ~start:t.experts ~stop:(t.experts + count)
  in
  let fill n = Value.broadcast (Value.indices [: n :]) ~dims:[: count :] in
  let rank =
    Value.sub (Value.sub positions (Value.gather starts ~dim:0 ~indices:ids)) (fill 1)
  in
  let capacity = fill t.capacity in
  let keep = Value.lt rank capacity in
  let end_slot = fill t.slots in
  let slots =
    Value.select
      ~mask:keep
      ~on_true:(Value.add (Value.mul ids capacity) rank)
      ~on_false:end_slot
  in
  let dropped =
    Value.eq slots end_slot |> fun mask -> Value.sum (Value.cast mask Int64)
  in
  ~slots:(Value.reshape slots ~dims), ~dropped
;;

let%fox dispatch
  (t : (t[@static]))
  ~(indices : (Value.t[@shape [ batch; time; k ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : blocks:(Value.t[@fox.spec block_spec t "width"])
    * slots:(Value.t[@shape [ batch; time; k ]])
    * dropped:(Value.t[@shape []])
  =
  let ~slots, ~dropped = (assign t [@fox]) indices in
  let dims = Value.dims indices in
  let width = Iarray.last_exn (Value.dims x) in
  (* All retained destinations are unique. Discard the extra overflow slot locally. *)
  let blocks =
    Value.reshape x ~dims:[: dims.:(0); dims.:(1); 1; width :]
    |> Value.broadcast ~dims:(Iarray.append dims [: width :])
    |> Value.scatter_add ~dim:0 ~indices:slots ~size:(t.slots + 1)
    |> Value.slice ~dim:0 ~start:0 ~stop:t.slots
    |> Value.reshape ~dims:[: t.experts; t.capacity; width :]
    |> Fox.Parallel.Group.all_to_all ~axis:t.axis ~split_axis:0 ~concat_axis:1
  in
  ~blocks, ~slots, ~dropped
;;

let%fox combine
  (t : (t[@static]))
  ~(slots : (Value.t[@shape [ batch; time; k ]]))
  ~(weights : (Value.t[@shape [ batch; time; k ]]))
  (outputs : (Value.t[@fox.spec block_spec t "outputs"]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let width = Iarray.last_exn (Value.dims outputs) in
  let ordered =
    Fox.Parallel.Group.all_to_all ~axis:t.axis ~split_axis:1 ~concat_axis:0 outputs
    |> Value.reshape ~dims:[: t.slots; width :]
    |> Value.pad ~padding:[: ~before:0, ~after:1; ~before:0, ~after:0 :]
    |> Value.gather ~dim:0 ~indices:slots
  in
  let dims = Value.dims weights in
  let keep = Value.lt slots (Value.broadcast (Value.indices [: t.slots :]) ~dims) in
  let weights =
    Value.select
      ~mask:keep
      ~on_true:weights
      ~on_false:(Value.broadcast (Value.scalar_like weights 0.) ~dims)
    |> Value.reshape ~dims:(Iarray.append dims [: 1 :])
    |> Value.broadcast ~dims:(Value.dims ordered)
  in
  Value.sum (Value.mul ordered weights) ~dims:(`Just [ 2 ])
;;
