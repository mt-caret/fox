open! Core
open! Ox
open! Fox_core
module Client = Openxla.Client
module Adam = Fox_optim.Make (Value)
module State = Adam.State

let state_spec = Fox.Spec.tree (module State)
let leaves state = Value_tree.flatten (State.tree_of_t state)
let scalar = Value.of_float ~type_:Float32

(* Fit a vector to the average of the targets seen by the replicas. *)
let%fox step
  ~(sharded : (bool[@static]))
  (state : (State.t[@fox.spec state_spec]))
  (target : (Value.t[@shape []]))
  (corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
  : (State.t[@fox.spec state_spec])
  =
  let%fox loss (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let residual = Value.sub x (Value.broadcast target ~dims:(Value.dims x)) in
    Value.mean (Value.mul residual residual)
  in
  let gradients = (Fox.grad loss [@fox]) (State.params state) in
  let learning_rate = scalar 0.1 in
  match sharded with
  | true ->
    (Adam.Sharded.adamw ~max_norm:1. ~weight_decay:0.01 () [@fox])
      ~learning_rate
      ~corrections
      ~gradients
      state
  | false ->
    let gradients =
      Fox.Parallel.pmean gradients |> (Adam.clip_by_global_norm ~max_norm:1. [@fox])
    in
    (Adam.adamw ~weight_decay:0.01 () [@fox]) ~learning_rate ~corrections ~gradients state
;;

let train ~client ~initial ~sharded ~steps =
  let replicas = Client.device_count client in
  let rank = Client.process_index client in
  let first = rank * Client.local_device_count client in
  let before = Client.bytes_in_use client in
  let states =
    ref
      (Fox_jit.device_put_sharded (module State) ~client (fun ~replica ->
         if sharded then Adam.Sharded.of_state initial ~replica ~replicas else initial))
  in
  let update =
    Fox.pmap ~client ~donate:(fun (state, _, _) -> leaves state) (step ~sharded)
  in
  Exn.protect
    ~finally:(fun () ->
      Iarray.iter !states ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release))
    ~f:(fun () ->
      let elements =
        List.sum
          (module Int)
          (leaves !states.:(0))
          ~f:(fun x -> Iarray.fold (Value.dims x) ~init:1 ~f:( * ))
      in
      let allocated () =
        Option.map2 before (Client.bytes_in_use client) ~f:(fun before after ->
          Int64.(after - before))
      in
      let uploaded_bytes = allocated () in
      for step = 1 to steps do
        let corrections = Adam.corrections ~type_:Float32 ~step () in
        states
        := Iarray.mapi !states ~f:(fun device state ->
             state, scalar (Float.of_int (first + device + 1)), corrections)
           |> update
      done;
      let trained_bytes = allocated () in
      if rank = 0
      then
        print_s
          [%message
            (replicas : int)
              (sharded : bool)
              (elements : int)
              (uploaded_bytes : int64 option)
              (trained_bytes : int64 option)];
      if sharded
      then Adam.Sharded.gather ~client !states
      else if rank <> 0
      then None
      else
        State.tree_of_t !states.:(0)
        |> Value_tree.map ~f:(fun x -> Value.of_tensor (Value.to_tensor_exn x))
        |> State.t_of_tree
        |> Option.some)
;;

let run ~cuda ~distributed ~width ~steps =
  if width <= 0 || steps <= 0 then invalid_arg "Width and step count must be positive";
  let client =
    match cuda, distributed with
    | false, false -> Client.cpus ~count:2
    | true, false -> Client.gpus ~devices:[: 0; 1 :] ()
    | false, true -> Client.distributed_gpus_from_env ()
    | true, true -> invalid_arg "Choose either -cuda or -distributed"
  in
  let initial =
    Tensor.zeros_of_shape { dims = [: width :]; type_ = T Float32 }
    |> Value.of_tensor
    |> Adam.init
  in
  let train = train ~client ~initial ~steps in
  let reference = train ~sharded:false in
  let sharded = train ~sharded:true in
  if Client.process_index client = 0
  then (
    let reference = Option.value_exn reference in
    let sharded = Option.value_exn sharded in
    List.iter2_exn (leaves reference) (leaves sharded) ~f:(fun expected actual ->
      if not (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual))
      then failwith "Sharded AdamW disagrees with the replicated update");
    let weight =
      Tensor.get_exn Float32 (Value.to_tensor_exn (State.params sharded)) [: 0 :]
    in
    print_s [%message (steps : int) (weight : Float32.t)]);
  Client.shutdown client
;;

let () =
  Command.basic
    ~summary:"Compare replicated and sharded AdamW"
    (let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use two GPUs"
     and distributed =
       flag "-distributed" no_arg ~doc:" Use the GPUs assigned to each openxla-run worker"
     and width = flag "-width" (optional_with_default 17 int) ~doc:"N Parameter count"
     and steps = flag "-steps" (optional_with_default 16 int) ~doc:"N AdamW updates" in
     fun () -> run ~cuda ~distributed ~width ~steps)
  |> Command_unix.run
;;
