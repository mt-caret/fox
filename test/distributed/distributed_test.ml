module Process = Unix
open! Core
open! Ox

let%expect_test "a bad index on one worker reaches both, including after donation" =
  let argv =
    [| "openxla-run"
     ; "--devices"
     ; "0,1"
     ; "--timeout-seconds"
     ; "90"
     ; "--"
     ; "./worker.exe"
    |]
  in
  let input = Process.open_process_args_in argv.(0) argv in
  let lines = In_channel.input_lines input in
  (match Process.close_process_in input with
   | WEXITED 0 -> ()
   | _ -> failwith "Distributed worker failed");
  List.sort lines ~compare:String.compare
  |> List.iter ~f:(fun line -> print_s (Sexp.of_string line));
  [%expect
    {|
    ((rank 0) (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (recovered ((Tensor (31) (dims (1)) (type_ Float))))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 2 Float)))
    ((rank 1) (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (recovered ((Tensor (31) (dims (1)) (type_ Float))))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 20 Float)))
    |}]
;;
