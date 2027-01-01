open! Core
open! Ox
open! Fox_core
module Client = Openxla.Client

let%fox gather ~(table : (Value.t[@shape [ rows ]])) ~(indices : (Value.t[@shape [ n ]]))
  : id:(Value.t[@shape []]) * total:(Value.t[@shape [ n ]])
  =
  let total = Value.gather table ~dim:0 ~indices |> Fox.Parallel.psum in
  ~id:(Fox.Parallel.axis_index ()), ~total
;;

let%fox collect ~(replicas : (int[@static])) (x : (Value.t[@shape []]))
  : (Value.t[@shape [ replicas ]])
  =
  let scale = Float.of_int (Fox.Parallel.axis_size ()) in
  Fox.Parallel.all_gather (Value.mul x (Value.of_float scale))
;;

let test_pmap () =
  let client = Client.distributed_gpus_from_env () in
  let rank = Client.process_index client in
  let local = Client.local_device_count client in
  let replicas = Client.device_count client in
  let replica device = (rank * local) + device in
  let run =
    Fox.pmap ~client ~result:`Host ~donate:(fun (~table, ~indices:_) -> [ table ]) gather
  in
  let tables () =
    Fox_jit.device_put_sharded (module Value) ~client (fun ~replica ->
      let x = Float.of_int replica in
      Value.of_tensor (Tensor.of_list Float [ 10. +. x; 20. +. x ]))
  in
  let submit tables ~index =
    Iarray.mapi tables ~f:(fun device table ->
      ~table, ~indices:(Value.indices [: index (replica device) :]))
    |> run
  in
  let first = tables () in
  (* Only the last global replica has a bad index. All workers need to observe it in the
     same call, then enter the next collective together. *)
  let invalid =
    Or_error.try_with (fun () ->
      let _ = submit first ~index:(fun r -> if r = replicas - 1 then 2 else 0) in
      ())
  in
  let owners =
    Iarray.map first ~f:(fun table ->
      Or_error.try_with (fun () -> Fox_jit.block_until_ready table))
  in
  let recovered = submit (tables ()) ~index:(fun r -> r % 2) in
  let exchanged =
    Iarray.init local ~f:(fun device ->
      let r = replica device in
      let seed =
        List.init replicas ~f:(fun i -> Float.of_int (if i = 0 then r else i + 4))
      in
      Value.of_float (Float.of_int (r + 1)), Value.of_tensor (Tensor.of_list Float seed))
    |> Fox.pmap ~client ~result:`Host (Fox.vjp (collect ~replicas))
  in
  Client.shutdown client;
  Iarray.iteri exchanged ~f:(fun device (~value, ~cotangent) ->
    let ~id, ~total = recovered.:(device) in
    let first_owner = owners.:(device) in
    [%message
      (rank : int)
        (device : int)
        (id : Value.t)
        (invalid : unit Or_error.t)
        (first_owner : unit Or_error.t)
        (total : Value.t)
        (value : Value.t)
        (cotangent : Value.t)]
    |> Sexp.to_string
    |> print_endline)
;;

let test_scan () =
  let client = Client.distributed_gpus_from_env () in
  let rank = Client.process_index client in
  let devices = Client.local_device_count client in
  let replicas = Client.device_count client in
  let table = Value.of_tensor (Tensor.of_list Float [ 1.; 4. ]) in
  let%fox step ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    let sum = Value.gather table ~indices:input ~dim:0 |> Fox.Parallel.psum in
    let next = Value.add carry sum in
    ~carry:next, ~output:next
  in
  let run = Fox.pmap_scan ~client ~result:`Host step in
  let call ~bad =
    Iarray.init devices ~f:(fun device ->
      let id = (rank * devices) + device in
      let middle = if bad && id = replicas - 1 then 2 else id % 2 in
      ~init:(Value.of_float (Float.of_int id)), ~inputs:(Value.indices [: 0; middle; 1 :]))
    |> run
  in
  let invalid = Or_error.try_with (fun () -> ignore (call ~bad:true)) in
  let results = call ~bad:false in
  Client.shutdown client;
  Iarray.iteri results ~f:(fun device (~carry, ~outputs) ->
    [%message
      (rank : int)
        (device : int)
        (invalid : unit Or_error.t)
        (carry : Value.t)
        (outputs : Value.t)]
    |> Sexp.to_string
    |> print_endline)
;;

let test_mesh () =
  let client = Client.distributed_gpus_from_env () in
  let rank = Client.process_index client in
  (* Global replica zero is rank one on [data]. [model] is local to each worker. *)
  let mesh = Mesh.create ~axes:[: "model", 1; "data", 2 :] ~devices:[: 1; 0 :] in
  let model = Mesh.axis mesh ~name:"model"
  and data = Mesh.axis mesh ~name:"data" in
  let module Group = Fox.Parallel.Group in
  let%fox communicate (x : (Value.t[@shape [ 2; 1 ]]))
    : coordinate:(Value.t[@shape []])
      * local:(Value.t[@shape [ 2; 1 ]])
      * message:(Value.t[@shape [ 2; 1 ]])
      * exchanged:(Value.t[@shape [ 1; 2 ]])
    =
    let local = Group.psum ~axis:model x in
    ( ~coordinate:(Group.axis_index ~axis:data ())
    , ~local
    , ~message:(Group.ppermute ~axis:data ~targets:[: None; Some 0 :] local)
    , ~exchanged:(Group.all_to_all ~axis:data ~split_axis:0 ~concat_axis:1 local) )
  in
  let x = Float.of_int (10 * rank) in
  let row =
    Tensor.of_list Float [ x +. 1.; x +. 2. ]
    |> Tensor.reshape ~dims:[: 2; 1 :]
    |> Value.of_tensor
  in
  let results = Fox.pmap ~client ~result:`Host communicate [: row :] in
  let%fox loss (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let keep = Group.all_gather ~axis:data x in
    let replay = Group.all_gather ~axis:data ~replay_in_remat:true (Value.mul x x) in
    Value.sum (Value.mul keep replay)
  in
  let pull = Fox.pmap ~client ~result:`Host (Fox.grad_and_value (Fox.remat loss)) in
  let gradients = pull [: Value.of_float (Float.of_int (rank + 1)) :] in
  let ~value, ~gradient = gradients.:(0) in
  (* Both tokens target the other worker's expert. Its capacity admits only the first. *)
  let module E = Fox_nn.Expert_parallel in
  let plan = E.create ~axis:data ~experts:2 ~capacity:1 in
  let%fox remote (x : (Value.t[@shape [ 2; 1 ]])) : (Value.t[@shape []]) =
    let owner = Group.axis_index ~axis:data () in
    let dims = [: 1; 2; 1 :] in
    let indices = Value.broadcast (Value.sub (Value.of_i64 #1L) owner) ~dims in
    let ~blocks, ~slots, ~dropped:_ =
      (E.dispatch plan [@fox]) ~indices (Value.reshape x ~dims)
    in
    let scale = Value.add (Value.of_float 1.) (Value.cast owner Float) in
    let weights = Value.broadcast (Value.of_float 1.) ~dims in
    Value.mul blocks (Value.broadcast scale ~dims:(Value.dims blocks))
    |> (E.combine plan [@fox]) ~slots ~weights
    |> Value.sum
  in
  let experts = Fox.pmap ~client ~result:`Host (Fox.grad_and_value remote) [: row :] in
  let ~value:expert_loss, ~gradient:expert_dx = experts.:(0) in
  Client.shutdown client;
  let ~coordinate, ~local, ~message, ~exchanged = results.:(0) in
  [%message
    (rank : int)
      (coordinate : Value.t)
      (local : Value.t)
      (message : Value.t)
      (exchanged : Value.t)
      (value : Value.t)
      (gradient : Value.t)
      (expert_loss : Value.t)
      (expert_dx : Value.t)]
  |> Sexp.to_string
  |> print_endline
;;

let () =
  match Sys.get_argv () with
  | [| _ |] -> test_pmap ()
  | [| _; "-scan" |] -> test_scan ()
  | [| _; "-mesh" |] -> test_mesh ()
  | _ -> invalid_arg "Expected worker.exe [-scan|-mesh]"
;;
