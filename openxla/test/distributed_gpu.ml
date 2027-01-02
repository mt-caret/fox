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
  | WEXITED _ | WSTOPPED _ | WSIGNALED _ -> failwith "Distributed GPU worker failed"
;;

let%expect_test "reversed replica groups, sums and peer values across two processes" =
  List.iter results ~f:print_s;
  [%expect
    {|
    ((process_id 0) (local_devices 1) (global_devices 2)
     (first
      ((replica 0) (total 21) (peer 11) (values (11 10)) (shard 20)
       (exchanged (1 0))))
     (second
      ((replica 0) (total 41) (peer 21) (values (21 20)) (shard 40)
       (exchanged (1 0))))
     (after_shutdown "FAILED_PRECONDITION: Distributed client has shut down"))
    ((process_id 1) (local_devices 1) (global_devices 2)
     (first
      ((replica 1) (total 21) (peer 10) (values (11 10)) (shard 22)
       (exchanged (11 10))))
     (second
      ((replica 1) (total 41) (peer 20) (values (21 20)) (shard 42)
       (exchanged (21 20))))
     (after_shutdown "FAILED_PRECONDITION: Distributed client has shut down"))
    |}]
;;

(* Keep gRPC diagnostics outside the expectation. Check both a normal listener and one
   willing to share its port with an unrelated server. *)
let occupied_port ~reuse =
  let socket = Process.socket PF_INET SOCK_STREAM 0 in
  Exn.protect
    ~finally:(fun () -> Process.close socket)
    ~f:(fun () ->
      Process.setsockopt socket SO_REUSEPORT reuse;
      Process.bind socket (ADDR_INET (Process.inet_addr_loopback, 0));
      Process.listen socket 1;
      let port =
        match Process.getsockname socket with
        | ADDR_INET (_, port) -> port
        | ADDR_UNIX _ -> assert false
      in
      Result.try_with (fun () ->
        Openxla.Client.distributed_gpus
          ~devices:[: 0 :]
          ~coordinator_address:("127.0.0.1:" ^ Int.to_string port)
          ~num_processes:1
          ~process_id:0
          ~timeout_seconds:1
          ()))
;;

let () = Openxla.Backend.load "../native/libopenxla.so"
let exclusive = occupied_port ~reuse:false
let shared = occupied_port ~reuse:true

let%expect_test "a coordinator cannot bind to an occupied port" =
  let open Expect_test_helpers_core in
  require_does_raise (fun () -> Result.ok_exn exclusive);
  [%expect {| ("Openxla.Error(\"UNKNOWN: Failed to start RPC server\")") |}];
  require_does_raise (fun () -> Result.ok_exn shared);
  [%expect {| ("Openxla.Error(\"UNKNOWN: Failed to start RPC server\")") |}]
;;
