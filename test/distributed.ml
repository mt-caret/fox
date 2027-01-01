open! Core
open! Ox
open! Expect_test_helpers_core
open Openxla

let%expect_test "distributed options are checked before any rendezvous" =
  let connect
    ?(coordinator_address = "127.0.0.1:12345")
    ?(process_id = 0)
    ?(num_processes = 2)
    ?(timeout_seconds = 10)
    ()
    =
    Client.distributed_gpus
      ~devices:[: 0 :]
      ~coordinator_address
      ~process_id
      ~num_processes
      ~timeout_seconds
      ()
  in
  require_does_raise (fun () -> connect ~coordinator_address:"localhost:0" ());
  [%expect
    {|
    (Invalid_argument
     "Openxla: expected a coordinator address of the form host:port")
    |}];
  require_does_raise (fun () -> connect ~process_id:2 ());
  [%expect {| (Invalid_argument "Openxla: process_id must be in [0, num_processes)") |}];
  require_does_raise (fun () -> connect ~num_processes:0 ());
  [%expect {| (Invalid_argument "Openxla: expected a positive 32-bit process count") |}];
  require_does_raise (fun () -> connect ~timeout_seconds:0 ());
  [%expect
    {| (Invalid_argument "Openxla: expected a positive 32-bit timeout in seconds") |}]
;;

let%expect_test "a local client has rank zero and needs no shutdown" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  Client.shutdown client;
  print_s [%message (Client.process_index client : int)];
  [%expect {| ("Client.process_index client" 0) |}]
;;

let%expect_test "a worker must use local GPU ordinals before contacting its peers" =
  let run ~visible ~count devices =
    let status =
      Stdlib.Sys.command
        [%string
          "CUDA_VISIBLE_DEVICES=%{visible} OPENXLA_LOCAL_DEVICE_COUNT=%{count#Int} \
           OPENXLA_LIBRARY=/missing ./distributed_worker.exe %{devices}"]
    in
    print_s [%message (status : int)]
  in
  run ~visible:"3" ~count:1 "3";
  [%expect
    {|
    Openxla: list all launcher GPUs in local order starting at 0
    (status 2)
    |}];
  run ~visible:"3,7" ~count:2 "0 2";
  [%expect
    {|
    Openxla: list all launcher GPUs in local order starting at 0
    (status 2)
    |}]
;;
