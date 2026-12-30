open! Base
open! Ox
open Stdlib.Bigarray
open Openxla

let read buffer = Genarray.get (Buffer.to_bigarray buffer ~kind:int64) [||]

let run client =
  let process_id = Client.process_index client in
  let builder = Builder.create "distributed_sum" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray S64 [::]) in
  let id = Op.replica_id builder in
  let sum = Op.all_reduce_sum input in
  let computation = Computation.tuple_iarray [: id; sum :] in
  let executable = Executable.compile_replicated client computation in
  let host = Genarray.create int64 c_layout [||] in
  let run ~offset =
    Genarray.set host [||] (Int64.of_int (offset + process_id));
    let x = Buffer.of_bigarray client host in
    let results = Executable.run_replicated executable [: [: x :] :] in
    let replica = read results.(0).(0) in
    let total = read results.(0).(1) in
    [%message (replica : int64) (total : int64)]
  in
  let first = run ~offset:10 in
  let second = run ~offset:20 in
  let local_devices = Client.local_device_count client in
  let global_devices = Client.device_count client in
  Client.shutdown client;
  Client.shutdown client;
  let after_shutdown =
    match Buffer.of_bigarray client host with
    | _ -> failwith "Accepted an upload after shutdown"
    | exception Error message -> message
  in
  [%message
    (process_id : int)
      (local_devices : int)
      (global_devices : int)
      (first : Sexp.t)
      (second : Sexp.t)
      (after_shutdown : string)]
  |> Sexp.to_string
  |> Stdlib.print_endline
;;

let () =
  let client =
    Client.distributed_gpus_from_env
      ~devices:[: 0 :]
      ~memory_fraction:0.1
      ~timeout_seconds:20
      ()
  in
  run client
;;
