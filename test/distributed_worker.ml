open! Base
open! Ox
open Stdlib.Bigarray
open Openxla

let read (buffer @ local) = Genarray.get (Buffer.to_bigarray buffer ~kind:int64) [||]

let receive (results @ unique) =
  match results with
  | [ [ id; sum ] ] ->
    let replica = Buffer.with_release id read in
    let total = Buffer.with_release sum read in
    [%message (replica : int64) (total : int64)]
  | _ -> failwith "Expected a replica ID and a sum on one local GPU"
;;

let run client =
  let process_id = Client.process_index client in
  let builder = Builder.create "distributed_sum" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray S64 [::]) in
  let id = Op.replica_id builder in
  let sum = Op.all_reduce_sum input in
  let aliases = [: { Computation.parameter = 0; output = 1 } :] in
  let computation = Computation.tuple_iarray ~aliases [: id; sum :] in
  let executable = Executable.compile_replicated client computation in
  let host = Genarray.create int64 c_layout [||] in
  let submit ~offset : Buffer.t list list @ unique =
    Genarray.set host [||] (Int64.of_int (offset + process_id));
    let x = Buffer.of_bigarray client host in
    Executable.run_replicated_donating_async executable [ [ Donate x ] ]
  in
  let first = submit ~offset:10 in
  let second = submit ~offset:20 in
  let first = receive first in
  let local_devices = Client.local_device_count client in
  let global_devices = Client.device_count client in
  Client.shutdown client;
  let second = receive second in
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
