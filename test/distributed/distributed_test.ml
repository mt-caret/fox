module Process = Unix
open! Core
open! Ox

let run ~devices_per_process =
  let argv =
    [| "openxla-run"
     ; "--devices"
     ; "0,1"
     ; "--devices-per-process"
     ; Int.to_string devices_per_process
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
  |> List.iter ~f:(fun line -> print_s (Sexp.of_string line))
;;

let%expect_test "a bad index on one worker reaches both, including after donation" =
  run ~devices_per_process:1;
  [%expect
    {|
    ((rank 0) (device 0) (id (Tensor 0 Int64))
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (total (Tensor (31) (dims (1)) (type_ Float)))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 2 Float)))
    ((rank 1) (device 0) (id (Tensor 1 Int64))
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (total (Tensor (31) (dims (1)) (type_ Float)))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 20 Float)))
    |}]
;;

let%expect_test "a single worker submits one local row per GPU" =
  run ~devices_per_process:2;
  [%expect
    {|
    ((rank 0) (device 0) (id (Tensor 0 Int64))
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (total (Tensor (31) (dims (1)) (type_ Float)))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 2 Float)))
    ((rank 0) (device 1) (id (Tensor 1 Int64))
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (first_owner
      (Error (Invalid_argument "Fox: device value has been donated")))
     (total (Tensor (31) (dims (1)) (type_ Float)))
     (value (Tensor (2 4) (dims (2)) (type_ Float)))
     (cotangent (Tensor 20 Float)))
    |}]
;;
