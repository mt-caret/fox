open! Core
open! Fox_core

let upload (type a) (module State : Treeable.S with type t = a) ~client (state : a) =
  let tree = State.tree_of_t state in
  let uploaded = ref [] in
  match
    Value_tree.flatten tree
    |> List.map ~f:(fun x ->
      let v = Fox_jit.device_put ~client x in
      uploaded := v :: !uploaded;
      v)
    |> fun values ->
    List.iter values ~f:Fox_jit.block_until_ready;
    Value_tree.unflatten values ~def:(Value_tree.to_def tree) |> State.t_of_tree
  with
  | state -> state
  | exception exn ->
    List.iter !uploaded ~f:Fox_jit.release;
    raise exn
;;
