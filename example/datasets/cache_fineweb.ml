open! Core
open! Ox
module Datasets = Fox_datasets.Datasets

let training_shards =
  Command.Arg_type.create (fun text ->
    let shards = Int.of_string text in
    let maximum = Datasets.fineweb_train_shards in
    if not (Int.between shards ~low:0 ~high:maximum)
    then
      raise_s
        [%message "Training shard count out of range" ~minimum:(0 : int) (maximum : int)];
    shards)
;;

let command =
  Command.basic
    ~summary:"Cache and verify the validation shard and a prefix of FineWeb training data"
    (let%map_open.Command shards =
       flag
         "-shards"
         (required training_shards)
         ~doc:"N Number of training shards to fetch (zero for validation only)"
     in
     fun () ->
       for index = 0 to shards do
         print_endline (Datasets.fineweb_shard ~index)
       done)
;;

let () = Command_unix.run command
