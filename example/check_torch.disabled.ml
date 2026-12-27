open! Core

let run ~check:_ ~f:_ =
  print_endline "Torch backend unavailable, skipping its comparison."
;;
