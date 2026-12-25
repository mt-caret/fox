open! Core
open! Fox_models

let () =
  Command_unix.run
  @@ Command.group
       ~summary:"Fox examples"
       [ "mnist", Mnist.command
       ; "nanogpt", Run_model.indexed_command Nanogpt.example
       ; "whisper", Run_model.indexed_command Whisper.example
       ; "vit", Run_model.command Vit.example
       ; "gcn", Run_model.indexed_command Gcn.example
       ]
;;
