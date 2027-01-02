open! Core
open! Ox
open! Async
open! Fox_core

module Tree = struct
  type t = Value_tree.t

  let tree_of_t = Fn.id
  let t_of_tree = Fn.id
end

(* Reject excess work before acquiring any references. Keeping snapshots in an unbounded
   queue can pin several full versions of a model in device memory. *)
let pending = ref None

let drain =
  lazy
    (Shutdown.at_shutdown (fun () ->
       match !pending with
       | None -> return ()
       | Some finished -> Ivar.read finished))
;;

let save (type a) (module T : Treeable.S with type t = a) ~path ~step ~seed state =
  if Shutdown.is_shutting_down ()
  then Deferred.Or_error.error_string "Fox_async.Checkpoint: scheduler is shutting down"
  else if Option.is_some !pending
  then Deferred.Or_error.error_string "Fox_async.Checkpoint: save already in progress"
  else (
    Lazy.force drain;
    let finished = Ivar.create () in
    pending := Some finished;
    let%map result =
      Deferred.Or_error.try_with ~extract_exn:true (fun () ->
        let ~tree, ~release = Fox_jit.Private.snapshot (T.tree_of_t state) in
        Monitor.protect
          ~finally:(fun () ->
            release ();
            return ())
          (fun () ->
            In_thread.run (fun () ->
              Fox_checkpoint.save (module Tree) ~path ~step ~seed tree)))
    in
    pending := None;
    Ivar.fill_exn finished ();
    result)
;;

let save_exn spec ~path ~step ~seed state =
  save spec ~path ~step ~seed state |> Deferred.Or_error.ok_exn
;;
