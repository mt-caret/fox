module Process = Unix
open! Core
open! Ox

let run ?(args = [||]) ~devices_per_process () =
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
  let input = Process.open_process_args_in argv.(0) (Array.append argv args) in
  let lines = In_channel.input_lines input in
  (match Process.close_process_in input with
   | WEXITED 0 -> ()
   | WEXITED _ | WSIGNALED _ | WSTOPPED _ -> failwith "Distributed worker failed");
  List.sort lines ~compare:String.compare
  |> List.iter ~f:(fun line -> print_s (Sexp.of_string line))
;;

let%expect_test "a bad index on one worker reaches both, including after donation" =
  run ~devices_per_process:1 ();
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
  run ~devices_per_process:2 ();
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

let%expect_test "a scan reports the middle-step error to all workers before the next call"
  =
  run ~args:[| "-scan" |] ~devices_per_process:1 ();
  [%expect
    {|
    ((rank 0) (device 0)
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (carry (Tensor 15 Float))
     (outputs (Tensor (2 7 15) (dims (3)) (type_ Float))))
    ((rank 1) (device 0)
     (invalid (Error (Invalid_argument "Fox: index out of bounds")))
     (carry (Tensor 16 Float))
     (outputs (Tensor (3 8 16) (dims (3)) (type_ Float))))
  |}]
;;

let%expect_test "groups respect orthogonal axes across workers and send from 0 to 1" =
  run ~args:[| "-mesh" |] ~devices_per_process:1 ();
  [%expect
    {|
    ((rank 0) (coordinate (Tensor 1 Int64))
     (local (Tensor ((1) (2)) (dims (2 1)) (type_ Float)))
     (message (Tensor ((0) (0)) (dims (2 1)) (type_ Float)))
     (exchanged (Tensor ((12 2)) (dims (1 2)) (type_ Float)))
     (value (Tensor 9 Float)) (gradient (Tensor 6 Float))
     (expert_loss (Tensor 1 Float))
     (expert_dx (Tensor ((1) (0)) (dims (2 1)) (type_ Float))))
    ((rank 1) (coordinate (Tensor 0 Int64))
     (local (Tensor ((11) (12)) (dims (2 1)) (type_ Float)))
     (message (Tensor ((1) (2)) (dims (2 1)) (type_ Float)))
     (exchanged (Tensor ((11 1)) (dims (1 2)) (type_ Float)))
     (value (Tensor 9 Float)) (gradient (Tensor 24 Float))
     (expert_loss (Tensor 22 Float))
     (expert_dx (Tensor ((2) (0)) (dims (2 1)) (type_ Float))))
    |}]
;;
