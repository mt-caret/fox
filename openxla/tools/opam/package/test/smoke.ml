open! Base
open Openxla

let () =
  let shape = Shape.create F32 [| 2; 3 |] in
  assert (Shape.num_elements shape = 6);
  match Client.cpu () with
  | exception Error _ -> ()
  | _ -> failwith "Expected a missing backend"
;;
