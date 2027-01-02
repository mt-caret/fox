open! Base
open! Ox
open Stdlib.Bigarray
open Openxla

let read (buffer @ local) = Genarray.get (Buffer.to_bigarray buffer ~kind:int64) [||]

let receive (results @ unique) =
  match results with
  | [ [ id; sum; incoming; gathered; shard; exchanged ] ] ->
    let replica = Buffer.with_release id read in
    let total = Buffer.with_release sum read in
    let peer = Buffer.with_release incoming read in
    let read_vector (buffer @ local) =
      let a = array1_of_genarray (Buffer.to_bigarray buffer ~kind:int64) in
      Array.init (Array1.dim a) ~f:(fun i -> a.{i})
    in
    let values = Buffer.with_release gathered read_vector in
    let exchanged = Buffer.with_release exchanged read_vector in
    let shard = Buffer.with_release shard read in
    [%message
      (replica : int64)
        (total : int64)
        (peer : int64)
        (values : int64 array)
        (shard : int64)
        (exchanged : int64 array)]
  | _ -> failwith "Expected six results on one local GPU"
;;

let run client =
  let process_id = Client.process_index client in
  let builder = Builder.create "distributed_sum" in
  let input = Op.parameter builder ~index:0 (Shape.create_iarray S64 [::]) in
  let id = Op.replica_id builder in
  let groups = Replica_groups.create [: [: 1; 0 :] :] in
  let sum = Op.all_reduce_sum ~groups input in
  let incoming = Op.collective_permute ~groups input ~targets:[: Some 1; Some 0 :] in
  let gathered =
    Op.all_gather ~groups (Op.reshape_iarray input [: 1 :]) ~axis:0 ~replicas:2
  in
  let shard =
    Op.reshape_iarray (Op.reduce_scatter_sum ~groups gathered ~axis:0 ~replicas:2) [::]
  in
  let exchanged =
    let row =
      Op.concatenate_iarray
        [: Op.reshape_iarray input [: 1 :]; Op.reshape_iarray id [: 1 :] :]
        ~axis:0
    in
    Op.all_to_all ~groups row ~split_axis:0 ~concat_axis:0 ~replicas:2
  in
  let aliases = [: { Computation.parameter = 0; output = 1 } :] in
  let computation =
    Computation.tuple_iarray ~aliases [: id; sum; incoming; gathered; shard; exchanged :]
  in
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
  let devices =
    match Stdlib.Sys.argv with
    | [| _ |] -> [: 0 :]
    | args -> Iarray.init (Array.length args - 1) ~f:(fun i -> Int.of_string args.(i + 1))
  in
  match
    Client.distributed_gpus_from_env ~devices ~memory_fraction:0.1 ~timeout_seconds:20 ()
  with
  | client -> run client
  | exception Invalid_argument message ->
    Stdlib.prerr_endline message;
    Stdlib.exit 2
;;
