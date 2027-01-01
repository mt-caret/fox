module Posix = Unix
open! Core
open! Ox
module Atomic = Stdlib.Atomic
module Signal = Stdlib.Sys

let usage =
  "openxla-run --devices 0,1 [--devices-per-process N] [--port PORT] [--timeout-seconds \
   N] -- COMMAND [ARG ...]"
;;

let decimal s = (not (String.is_empty s)) && String.for_all s ~f:Char.is_digit

let uuid_prefix id ~prefix =
  match String.chop_prefix id ~prefix with
  | Some uuid when (not (String.is_empty uuid)) && String.length uuid <= 36 ->
    String.for_alli uuid ~f:(fun i c ->
      match i with
      | 8 | 13 | 18 | 23 -> Char.equal c '-'
      | _ -> Char.is_hex_digit c)
  | _ -> false
;;

(* CUDA treats "0", "00" and " 0" as the same device. Keep GPU UUID prefixes and both
   formats of MIG identifiers intact so the driver can resolve them. *)
let normalize_device ordinal id =
  let id = String.strip id in
  if decimal id
  then (
    let digits = String.lstrip id ~drop:(Char.equal '0') in
    if String.is_empty digits then "0" else digits)
  else (
    match String.split id ~on:'/' with
    | [ name ] when uuid_prefix name ~prefix:"GPU-" || uuid_prefix name ~prefix:"MIG-" ->
      id
    | [ parent; gpu; compute ]
      when uuid_prefix parent ~prefix:"MIG-GPU-" && decimal gpu && decimal compute -> id
    | _ ->
      invalid_arg
        (Printf.sprintf "Invalid CUDA_VISIBLE_DEVICES entry at ordinal %d" ordinal))
;;

let visible_devices ids =
  (* CUDA stops at an invalid entry. Validating only the requested ordinals could expose
     devices after that entry when we split the list. *)
  let ids = String.split ids ~on:',' |> List.mapi ~f:normalize_device in
  if List.contains_dup ids ~compare:String.Caseless.compare
  then invalid_arg "Duplicate devices in CUDA_VISIBLE_DEVICES";
  ids
;;

let partition ~devices ~devices_per_process =
  let ordinals =
    String.split devices ~on:','
    |> List.map ~f:(fun s ->
      match Int.of_string_opt s with
      | Some n when n >= 0 -> n
      | _ -> invalid_arg "Expected nonnegative GPU ordinals")
  in
  let available = Option.map (Sys.getenv "CUDA_VISIBLE_DEVICES") ~f:visible_devices in
  let devices =
    List.map ordinals ~f:(fun ordinal ->
      match available with
      | None -> Int.to_string ordinal
      | Some ids ->
        (match List.nth ids ordinal with
         | Some id -> id
         | None -> invalid_arg "GPU ordinal outside CUDA_VISIBLE_DEVICES"))
  in
  if List.contains_dup devices ~compare:String.compare
  then invalid_arg "Workers must use distinct GPUs";
  if devices_per_process < 1 || List.length devices % devices_per_process <> 0
  then invalid_arg "--devices-per-process must be positive and divide the device count";
  List.chunks_of devices ~length:devices_per_process
;;

let coordinator_port requested =
  let socket = Posix.socket Posix.PF_INET Posix.SOCK_STREAM 0 in
  Exn.protect
    ~finally:(fun () -> Posix.close socket)
    ~f:(fun () ->
      (* Check explicit ports before any worker can contact another job's coordinator. *)
      (try Posix.bind socket (Posix.ADDR_INET (Posix.inet_addr_loopback, requested)) with
       | Posix.Unix_error (EADDRINUSE, _, _) ->
         invalid_arg "Coordinator port is already in use");
      match Posix.getsockname socket with
      | ADDR_INET (_, port) -> port
      | ADDR_UNIX _ -> assert false)
;;

let spawn ~coordinator ~devices ~process_id ~num_processes ~prog ~argv =
  let env =
    [ "OPENXLA_COORDINATOR_ADDRESS", coordinator
    ; "OPENXLA_PROCESS_ID", Int.to_string process_id
    ; "OPENXLA_NUM_PROCESSES", Int.to_string num_processes
    ; "OPENXLA_LOCAL_DEVICE_COUNT", Int.to_string (List.length devices)
    ; "CUDA_VISIBLE_DEVICES", String.concat devices ~sep:","
    ]
  in
  (* Start the worker in a new session so a wrapper and its children can be terminated
     together. The workers inherit the launcher's standard streams. *)
  Core_unix.fork_exec ~prog ~argv ~env:(`Extend env) ~preexec:[ Setsid () ] ()
;;

let kill pid =
  try Posix.kill pid Signal.sigkill with
  | Posix.Unix_error (ESRCH, _, _) -> ()
;;

let run ~devices ~devices_per_process ~port ~timeout ~command =
  if port < 0 || port > 65535 then invalid_arg "Invalid coordinator port";
  if timeout < 0 then invalid_arg "Expected a nonnegative timeout";
  let groups = partition ~devices ~devices_per_process in
  let prog, argv =
    match command with
    | Some (prog :: _ as argv) -> prog, argv
    | None | Some [] -> invalid_arg "Missing command"
  in
  let coordinator = "127.0.0.1:" ^ Int.to_string (coordinator_port port) in
  let workers = Hashtbl.create (module Pid) in
  let interrupted = Atomic.make 0 in
  let signals =
    [ Signal.sigint; Signal.sigterm; Signal.sighup; Signal.sigquit; Signal.sigalrm ]
  in
  let trap handler =
    List.iter signals ~f:(fun signal -> Signal.Safe.set_signal signal handler)
  in
  let cleanup () =
    trap Signal.Signal_ignore;
    Hashtbl.iter_keys workers ~f:(fun pid -> kill (-Pid.to_int pid));
    Hashtbl.iter_keys workers ~f:(fun pid ->
      ignore (Core_unix.waitpid pid : Core_unix.Exit_or_signal.t))
  in
  Exn.protect ~finally:cleanup ~f:(fun () ->
    trap (Signal.Signal_handle (fun signal -> Atomic.set interrupted signal));
    if timeout > 0 then ignore (Posix.alarm timeout : int);
    let num_processes = List.length groups in
    List.iteri groups ~f:(fun process_id devices ->
      let pid = spawn ~coordinator ~devices ~process_id ~num_processes ~prog ~argv in
      Hashtbl.add_exn workers ~key:pid ~data:process_id);
    let rec wait () =
      let signal = Atomic.get interrupted in
      if signal = Signal.sigalrm
      then (
        Stdlib.prerr_endline "openxla-run: job timed out";
        124)
      else if signal <> 0
      then 1
      else if Hashtbl.is_empty workers
      then 0
      else (
        match Core_unix.wait_nohang `Any with
        | None ->
          Posix.sleepf 0.02;
          wait ()
        | exception Posix.Unix_error (EINTR, _, _) -> wait ()
        | Some (pid, status) ->
          let rank = Hashtbl.find_exn workers pid in
          Hashtbl.remove workers pid;
          kill (-Pid.to_int pid);
          (match status with
           | Ok () -> wait ()
           | Error (`Exit_non_zero code) ->
             Stdlib.Printf.eprintf
               "openxla-run: process %d exited with status %d\n%!"
               rank
               code;
             code
           | Error (`Signal _) ->
             Stdlib.Printf.eprintf
               "openxla-run: process %d terminated by a signal\n%!"
               rank;
             1))
    in
    wait ())
;;

let command =
  Command.basic
    ~summary:"Run a local OpenXLA job with disjoint GPU assignments."
    ~readme:(fun () -> usage)
    (let open Command.Let_syntax in
     let full_flag name kind ~doc =
       Command.Param.flag ~full_flag_required:() name kind ~doc
     in
     let%map_open devices =
       full_flag
         "--devices"
         (required string)
         ~doc:"IDS Visible GPU ordinals, separated by commas"
     and devices_per_process =
       full_flag
         "--devices-per-process"
         (optional_with_default 1 int)
         ~doc:"N GPUs per process, in order (default one)"
     and port =
       full_flag
         "--port"
         (optional_with_default 0 int)
         ~doc:"PORT Loopback coordinator port (default automatic)"
     and timeout =
       full_flag
         "--timeout-seconds"
         (optional_with_default 0 int)
         ~doc:"N Total time limit (default unlimited)"
     and command =
       full_flag "--" escape ~doc:"COMMAND [ARG ...] Program to run on every worker"
     in
     fun () ->
       let status =
         try run ~devices ~devices_per_process ~port ~timeout ~command with
         | Invalid_argument message ->
           eprintf "openxla-run: %s\n%s\n%!" message usage;
           2
         | Posix.Unix_error (err, _, arg) ->
           eprintf "openxla-run: %s: %s\n%!" arg (Posix.error_message err);
           1
       in
       Stdlib.exit status)
;;

(* Support --flag=value on the launcher side only. Everything after the first separator
   belongs to the child, including any further separators. *)
let () =
  let argv = Sys.get_argv () |> Array.to_list in
  let launcher, child =
    List.tl_exn argv |> List.split_while ~f:(Fn.non (String.equal "--"))
  in
  let launcher =
    List.concat_map launcher ~f:(fun arg ->
      match String.lsplit2 arg ~on:'=' with
      | Some
          ( (("--devices" | "--devices-per-process" | "--port" | "--timeout-seconds") as
             name)
          , value ) -> [ name; value ]
      | None | Some _ -> [ arg ])
  in
  Command_unix.run ~argv:(List.hd_exn argv :: (launcher @ child)) command
;;
