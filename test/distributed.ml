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

let launch args =
  let status =
    Stdlib.Sys.command ("CUDA_VISIBLE_DEVICES=7,3 ../bin/openxla_run.exe " ^ args)
  in
  print_s [%message (status : int)]
;;

let%expect_test "the launcher remaps visible GPUs and propagates worker failures" =
  launch
    {|--devices 1,0 -- sh -c 'echo "$OPENXLA_PROCESS_ID $OPENXLA_NUM_PROCESSES $CUDA_VISIBLE_DEVICES"' | sort|};
  [%expect {|
    0 2 3
    1 2 7
    (status 0)
    |}];
  launch {|--devices 0,0 -- true|};
  [%expect
    {|
    openxla-run: Duplicate GPU ordinal
    openxla-run --devices 0,1 [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch
    {|--devices 0,1 --timeout-seconds 5 -- sh -c 'if [ "$OPENXLA_PROCESS_ID" = 1 ]; then exit 19; else exec sleep 60; fi'|};
  [%expect {|
    openxla-run: process 1 exited with status 19
    (status 19)
    |}];
  launch {|--devices 0,1 --timeout-seconds 1 -- sleep 60|};
  [%expect {|
    openxla-run: job timed out
    (status 124)
    |}]
;;
