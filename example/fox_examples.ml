open! Core
open! Fox_models

let () =
  Command_unix.run
  @@ Command.group
       ~summary:"Fox examples"
       [ "mnist", Mnist.command
       ; ( "nanogpt"
         , Run_model.indexed_command
             ~training:(Task (Nanogpt.training, Nanogpt.dataset))
             Nanogpt.example )
       ; ( "whisper"
         , Run_model.indexed_command
             ~training:(Task (Whisper.training, Whisper.dataset))
             Whisper.example )
       ; "vit", Run_model.command ~training:(Task (Vit.training, Vit.dataset)) Vit.example
       ; ( "gcn"
         , Run_model.indexed_command
             ~training:(Task (Gcn.training, Gcn.dataset))
             Gcn.example )
       ]
;;
