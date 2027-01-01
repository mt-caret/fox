module Process = Unix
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

let launch ?(visible = "7,3") args =
  (* A surviving descendant would keep the pipe open and print "escaped". *)
  let output =
    Process.open_process_in
      ("CUDA_VISIBLE_DEVICES="
       ^ Stdlib.Filename.quote visible
       ^ " ../bin/openxla_run.exe "
       ^ args)
  in
  print_string (In_channel.input_all output);
  let status =
    match Process.close_process_in output with
    | WEXITED status -> status
    | WSIGNALED _ | WSTOPPED _ -> failwith "Launcher interrupted"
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
    openxla-run: Workers must use distinct GPUs
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch ~visible:"7,7" {|--devices 0,1 -- true|};
  [%expect
    {|
    openxla-run: Duplicate devices in CUDA_VISIBLE_DEVICES
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch ~visible:"0, 00 " {|--devices 0,1 -- true|};
  [%expect
    {|
    openxla-run: Duplicate devices in CUDA_VISIBLE_DEVICES
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch
    ~visible:" 0003 , GPU-a123, MIG-GPU-b456/1/2 "
    {|--devices 2,0,1 -- sh -c 'echo "$OPENXLA_PROCESS_ID $CUDA_VISIBLE_DEVICES"' | sort|};
  [%expect {|
    0 MIG-GPU-b456/1/2
    1 3
    2 GPU-a123
    (status 0)
    |}];
  launch
    {|--devices 0,1 --timeout-seconds 5 -- sh -c '
        (sleep 2; echo escaped) &
        if [ "$OPENXLA_PROCESS_ID" = 1 ]; then exit 19; else wait; fi'|};
  [%expect {|
    openxla-run: process 1 exited with status 19
    (status 19)
    |}];
  launch {|--devices 0,1 --timeout-seconds 1 -- sh -c '(sleep 2; echo escaped) & wait'|};
  [%expect {|
    openxla-run: job timed out
    (status 124)
    |}];
  launch {|--devices 0 -- sh -c 'kill -HUP "$PPID"; sleep 2; echo escaped'|};
  [%expect {| (status 1) |}]
;;

let%expect_test "a worker cannot skip an invalid part of the inherited GPU list" =
  let select_last visible = launch ~visible {|--devices 2 -- echo launched|} in
  select_last "0,-1,1";
  [%expect
    {|
    openxla-run: Invalid CUDA_VISIBLE_DEVICES entry at ordinal 1
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  select_last "0,,1";
  [%expect
    {|
    openxla-run: Invalid CUDA_VISIBLE_DEVICES entry at ordinal 1
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  select_last "0,00,1";
  [%expect
    {|
    openxla-run: Duplicate devices in CUDA_VISIBLE_DEVICES
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  select_last "0,GPU-invalid,1";
  [%expect
    {|
    openxla-run: Invalid CUDA_VISIBLE_DEVICES entry at ordinal 1
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}]
;;

let%expect_test "GPU prefixes and both MIG identifier formats pass through intact" =
  launch
    ~visible:
      "GPU-abcdef01,MIG-aaaa0000-bbbb-cccc-dddd-eeeeeeeeeeee,MIG-GPU-12345678-90ab-cdef-0123-456789abcdef/2/0"
    {|--devices 1,0,2 -- sh -c 'echo "$OPENXLA_PROCESS_ID $CUDA_VISIBLE_DEVICES"' | sort|};
  [%expect
    {|
    0 MIG-aaaa0000-bbbb-cccc-dddd-eeeeeeeeeeee
    1 GPU-abcdef01
    2 MIG-GPU-12345678-90ab-cdef-0123-456789abcdef/2/0
    (status 0)
    |}]
;;

let%expect_test "multi-GPU workers preserve the requested order and own equal groups" =
  launch
    ~visible:"8,3,7,5"
    {|--devices 1,3,2,0 --devices-per-process 2 -- sh -c '
        echo "$OPENXLA_PROCESS_ID $OPENXLA_NUM_PROCESSES $OPENXLA_LOCAL_DEVICE_COUNT $CUDA_VISIBLE_DEVICES"' | sort|};
  [%expect {|
    0 2 2 3,5
    1 2 2 7,8
    (status 0)
    |}];
  launch ~visible:"0,1,2" {|--devices 0,1,2 --devices-per-process 2 -- echo launched|};
  [%expect
    {|
    openxla-run: --devices-per-process must be positive and divide the device count
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch {|--devices 0,1 --devices-per-process 0 -- echo launched|};
  [%expect
    {|
    openxla-run: --devices-per-process must be positive and divide the device count
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}];
  launch
    ~visible:"3,7,03,5"
    {|--devices 0,1,2,3 --devices-per-process 2 -- echo launched|};
  [%expect
    {|
    openxla-run: Duplicate devices in CUDA_VISIBLE_DEVICES
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}]
;;

let%expect_test "a worker must use local GPU ordinals before contacting its peers" =
  launch {|--devices 1 -- env OPENXLA_LIBRARY=/missing ./distributed_worker.exe 3|};
  [%expect
    {|
    Openxla: list all launcher GPUs in local order starting at 0
    openxla-run: process 0 exited with status 2
    (status 2)
    |}];
  launch
    {|--devices 1,0 --devices-per-process 2 -- env OPENXLA_LIBRARY=/missing ./distributed_worker.exe 0 2|};
  [%expect
    {|
    Openxla: list all launcher GPUs in local order starting at 0
    openxla-run: process 0 exited with status 2
    (status 2)
    |}]
;;

let%expect_test "an occupied coordinator port prevents all workers from starting" =
  let socket = Process.socket PF_INET SOCK_STREAM 0 in
  Exn.protect
    ~finally:(fun () -> Process.close socket)
    ~f:(fun () ->
      Process.bind socket (ADDR_INET (Process.inet_addr_loopback, 0));
      Process.listen socket 1;
      match Process.getsockname socket with
      | ADDR_INET (_, port) ->
        launch [%string "--devices 0,1 --port %{port#Int} -- echo started"]
      | ADDR_UNIX _ -> assert false);
  [%expect
    {|
    openxla-run: Coordinator port is already in use
    openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds N] -- COMMAND [ARG ...]
    (status 2)
    |}]
;;
