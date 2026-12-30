module Process = Unix
open! Core
open! Ox

(* Capture worker stdout separately from asynchronous PJRT and CUDA diagnostics. *)
let results =
  let args =
    [| "env"
     ; "OPENXLA_LIBRARY=../native/libopenxla.so"
     ; "../bin/openxla_run.exe"
     ; "--devices"
     ; "0,1"
     ; "--timeout-seconds"
     ; "120"
     ; "--"
     ; "./distributed_worker.exe"
    |]
  in
  let input = Process.open_process_args_in args.(0) args in
  let lines = In_channel.input_lines input in
  match Process.close_process_in input with
  | WEXITED 0 -> List.sort lines ~compare:String.compare |> List.map ~f:Sexp.of_string
  | _ -> failwith "Distributed GPU worker failed"
;;

let%expect_test "both processes see their own replica ID and the same global sums" =
  List.iter results ~f:print_s;
  [%expect
    {|
    ((process_id 0) (local_devices 1) (global_devices 2)
     (first ((replica 0) (total 21))) (second ((replica 0) (total 41)))
     (after_shutdown "FAILED_PRECONDITION: Distributed client has shut down"))
    ((process_id 1) (local_devices 1) (global_devices 2)
     (first ((replica 1) (total 21))) (second ((replica 1) (total 41)))
     (after_shutdown "FAILED_PRECONDITION: Distributed client has shut down"))
    |}]
;;
