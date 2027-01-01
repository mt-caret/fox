open! Core
open! Ox
open! Fox_core
module Client = Openxla.Client
module Layout = Sharding.Tree

module Weights = struct
  type t = Value.t iarray

  let tree_of_t weights =
    Iarray.mapi weights ~f:(fun i weight -> Int.to_string i, Value_tree.of_value weight)
    |> Iarray.to_list
    |> String.Map.of_alist_exn
    |> Value_tree.node
  ;;

  let t_of_tree tree =
    Iarray.init (Value_tree.num_children_exn tree) ~f:(fun i ->
      Value_tree.get_exn tree (Int.to_string i) |> Value_tree.to_value_exn)
  ;;
end

module Adam = Fox_optim.Make (Weights)
module State = Adam.State

type mode =
  | Replicated
  | Retain
  | Replay
  | Scan
[@@deriving sexp_of]

(* Keep one leaf per unrolled matrix. Scanning puts the local shards in one leaf with a
   leading layer dimension. The optimizer sees the same layout as the model. *)
let prepare mode weights =
  match mode with
  | Replicated | Retain | Replay -> weights
  | Scan -> [: Fox.stack_host (module Value) weights :]
;;

let weights_spec = Fox.Spec.tree (module Weights)
let state_spec = Fox.Spec.tree (module State)
let leaves state = State.tree_of_t state |> Value_tree.flatten

(* One gather per block. The VJP returns a reduced shard for that matrix. *)
let%fox block
  ~(layout : (Sharding.t[@static]))
  ~(replay_in_remat : (bool[@static]))
  ~(carry : (Value.t[@shape [ batch; width ]]))
  ~(input : (Value.t[@shape [ rows; width ]]))
  : carry:(Value.t[@shape [ batch; width ]]) * output:unit
  =
  let weight = (Fox_nn.gather_shards ~layout ~replay_in_remat () [@fox]) input in
  ~carry:(Value.tanh (Value.matmul carry weight)), ~output:()
;;

let%fox step
  ~(matrix : (Sharding.t[@static]))
  ~(params : (Layout.t[@static]))
  ~(mode : (mode[@static]))
  ~(state : (State.t[@fox.spec state_spec]))
  ~(examples : (Value.t[@shape [ 1; 1; batch; width ]]))
  ~(corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
  : (State.t[@fox.spec state_spec])
  =
  let dims = Iarray.subo (Value.dims examples) ~pos:2 in
  let x = Value.reshape examples ~dims in
  let replay_in_remat =
    match mode with
    | Replicated | Retain -> false
    | Replay | Scan -> true
  in
  let layer = Fox.remat (block ~layout:matrix ~replay_in_remat) in
  let%fox loss (weights : (Weights.t[@fox.spec weights_spec])) : (Value.t[@shape []]) =
    let y =
      match mode, weights with
      | Scan, [: stack :] ->
        let ~carry, ~outputs:() = Fox.Control.scan layer ~init:x stack in
        carry
      | Scan, _ -> invalid_arg "Expected a single stack of parameter shards"
      | (Replicated | Retain | Replay), _ ->
        let apply = layer [@fox] in
        Iarray.fold weights ~init:x ~f:(fun carry input ->
          let ~carry, ~output:() = apply ~carry ~input in
          carry)
    in
    let error = Value.sub y x in
    Value.mean (Value.mul error error)
  in
  let gradients =
    (Fox.grad loss [@fox]) (State.params state)
    |> (Adam.average_sharded_gradients ~layout:params [@fox])
    |> (Adam.clip_shards_by_global_norm ~layout:params ~max_norm:0.1 [@fox])
  in
  (Adam.adamw ~eps:1e-3 ~weight_decay:0.01 () [@fox])
    ~learning_rate:(Value.of_float32 0.01s)
    ~corrections
    ~gradients
    state
;;

let initial matrix ~mode ~layers ~replica =
  let dims = (Sharding.local_shape matrix).dims in
  let { Sharding.offsets; lengths } = Sharding.slice matrix ~replica in
  let weight salt =
    Tensor.init Float32 ~dims ~f:(fun i ->
      if i.:(0) >= lengths.:(0)
      then 0.s
      else (
        let row = i.:(0) + offsets.:(0) in
        let phase = Float.of_int (salt + (row * 7) + (i.:(1) * 5)) in
        Float32.of_float (Float.sin phase /. Float.sqrt (Float.of_int dims.:(1)))))
    |> Value.of_tensor
  in
  Iarray.init layers ~f:(fun i -> weight (i + 1)) |> prepare mode |> Adam.init
;;

let batch ~replica ~batch_size ~width =
  Tensor.init Float32 ~dims:[: 1; 1; batch_size; width :] ~f:(fun i ->
    let row = (replica * batch_size) + i.:(2) in
    Float32.of_float (Float.cos (Float.of_int ((row * 3) + i.:(3)))))
  |> Value.of_tensor
;;

let train ~client ~mesh ~width ~layers ~batch_size ~steps mode ~after =
  let fsdp =
    match mode with
    | Replicated -> None
    | Retain | Replay | Scan -> Some "fsdp"
  in
  let replicas = Mesh.replicas mesh in
  let size axis = Mesh.Axis.size (Mesh.axis mesh ~name:axis) in
  let shape dims : Shape.t = { dims; type_ = T Float32 } in
  let matrix =
    Sharding.create
      mesh
      ~padding:`Zero
      ~global:(shape [: width; width :])
      ~axes:[: fsdp; None :]
  in
  let params =
    match mode with
    | Replicated | Retain | Replay ->
      List.init layers ~f:(fun i -> Int.to_string i, Layout.leaf matrix) |> Layout.node
    | Scan ->
      let stack =
        Sharding.create
          mesh
          ~padding:`Zero
          ~global:(shape [: layers; width; width :])
          ~axes:[: None; fsdp; None :]
      in
      Layout.node [ "0", Layout.leaf stack ]
  in
  let state =
    Layout.node [ "params", params; "first_moment", params; "second_moment", params ]
  in
  let examples =
    Sharding.create
      mesh
      ~global:(shape [: size "fsdp"; size "data"; batch_size; width :])
      ~axes:[: Some "fsdp"; Some "data"; None; None :]
    |> Layout.leaf
  in
  let scalar = Layout.leaf (Sharding.create mesh ~global:(shape [::]) ~axes:[::]) in
  let corrections = Layout.pair ~fst:scalar ~snd:scalar in
  let input = Layout.pair ~fst:state ~snd:(Layout.pair ~fst:examples ~snd:corrections) in
  let transfers = Fox_jit.Transfers.create () in
  let update =
    Fox.shard_map
      ~client
      ~mesh
      ~input
      ~output:state
      ~donate:(fun (~state, ~examples:_, ~corrections:_) -> leaves state)
      ~transfers
      (step ~matrix ~params ~mode)
  in
  let rank = Client.process_index client in
  let local = Client.local_device_count client in
  let first = rank * local in
  let batches =
    Iarray.init local ~f:(fun i -> batch ~replica:(first + i) ~batch_size ~width)
  in
  let states =
    ref (Fox_jit.device_put_sharded (module State) ~client (initial matrix ~mode ~layers))
  in
  Exn.protect
    ~finally:(fun () ->
      Iarray.iter !states ~f:(fun state -> List.iter (leaves state) ~f:Fox_jit.release))
    ~f:(fun () ->
      for step = 1 to steps do
        let corrections = Adam.corrections ~type_:Float32 ~step () in
        states
        := Iarray.mapi !states ~f:(fun device state ->
             ~state, ~examples:batches.:(device), ~corrections)
           |> update
      done;
      if rank = 0
      then (
        let elements =
          List.sum
            (module Int)
            (leaves !states.:(0))
            ~f:(fun x -> Iarray.fold (Value.dims x) ~init:1 ~f:( * ))
        in
        print_s
          [%message
            (mode : mode)
              (replicas : int)
              (layers : int)
              (steps : int)
              ~state_elements_per_replica:(elements : int)
              ~local_donations:(Fox_jit.Transfers.donations transfers : int)
              ~training_downloads:(Fox_jit.Transfers.downloads transfers : int)]);
      after ~layout:state !states)
;;

let download ~layout states =
  let host =
    Iarray.map states ~f:(fun state ->
      State.tree_of_t state
      |> Value_tree.map ~f:(fun x -> Value.of_tensor (Value.to_tensor_exn x)))
  in
  ~layout, ~host
;;

let run ~cuda ~distributed ~fsdp_size ~width ~layers ~batch_size ~steps ~only =
  if width < 1 || layers < 1 || batch_size < 1 || steps < 1
  then invalid_arg "Expected positive dimensions and step count";
  let client =
    match cuda, distributed with
    | false, false -> Client.cpus ~count:4
    | true, false -> Client.gpus ~devices:[: 0; 1 :] ~memory_fraction:0.2 ()
    | false, true -> Client.distributed_gpus_from_env ~memory_fraction:0.2 ()
    | true, true -> invalid_arg "Choose either -cuda or -distributed"
  in
  Exn.protect
    ~finally:(fun () -> Client.shutdown client)
    ~f:(fun () ->
      let replicas = Client.device_count client in
      if fsdp_size < 1 || replicas % fsdp_size <> 0
      then invalid_arg "Expected -fsdp-size to divide the replica count";
      let mesh =
        Mesh.create
          ~axes:[: "fsdp", fsdp_size; "data", replicas / fsdp_size :]
          ~devices:(Iarray.init replicas ~f:(fun i -> replicas - 1 - i))
      in
      let train mode ~after =
        train ~client ~mesh ~width ~layers ~batch_size ~steps mode ~after
      in
      match only with
      | Some mode -> train mode ~after:(fun ~layout:_ _ -> ())
      | None ->
        let ~layout:_, ~host = train Replicated ~after:download in
        let ~params, ~first_moment, ~second_moment = State.t_of_tree host.:(0) in
        let first = Client.process_index client * Client.local_device_count client in
        List.iter [ Retain; Replay; Scan ] ~f:(fun mode ->
          let ~layout, ~host = train mode ~after:download in
          let reference =
            State.tree_of_t
              ( ~params:(prepare mode params)
              , ~first_moment:(prepare mode first_moment)
              , ~second_moment:(prepare mode second_moment) )
          in
          Iarray.iteri host ~f:(fun device actual ->
            let replica = first + device in
            let expected = Layout.partition layout ~replica reference in
            List.iter2_exn
              (Value_tree.flatten expected)
              (Value_tree.flatten actual)
              ~f:(fun expected actual ->
                if not
                     (Tensor.allclose
                        (Value.to_tensor_exn expected)
                        (Value.to_tensor_exn actual))
                then
                  raise_s
                    [%message
                      "Sharded state differs from replicated AdamW"
                        (mode : mode)
                        (replica : int)])));
        if Client.process_index client = 0
        then print_endline "All sharded updates match replicated AdamW")
;;

let () =
  let mode =
    Command.Arg_type.create (function
      | "replicated" -> Replicated
      | "retain" -> Retain
      | "replay" -> Replay
      | "scan" -> Scan
      | _ -> invalid_arg "Expected replicated, retain, replay or scan")
  in
  Command.basic
    ~summary:"Compare retained and replayed parameter gathers"
    (let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use two GPUs"
     and distributed = Training_launch.distributed
     and fsdp_size =
       flag "-fsdp-size" (optional_with_default 2 int) ~doc:"N Ranks per parameter group"
     and width = flag "-width" (optional_with_default 9 int) ~doc:"N Matrix width"
     and layers = flag "-layers" (optional_with_default 2 int) ~doc:"N Blocks"
     and batch_size =
       flag "-batch" (optional_with_default 4 int) ~doc:"N Examples per replica"
     and steps = flag "-steps" (optional_with_default 3 int) ~doc:"N AdamW updates"
     and only =
       flag
         "-only"
         (optional mode)
         ~doc:"MODE Profile replicated, retain, replay or scan alone"
     in
     fun () -> run ~cuda ~distributed ~fsdp_size ~width ~layers ~batch_size ~steps ~only)
  |> Command_unix.run
;;
