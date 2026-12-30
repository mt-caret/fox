open! Base
open! Ox
module Arg = Stdlib.Arg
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

let parse () =
  let devices = ref None in
  let devices_per_process = ref 1 in
  let port = ref 0 in
  let timeout = ref 0 in
  let command = ref [] in
  let options =
    [ ( "--devices"
      , Arg.String (fun s -> devices := Some s)
      , "Comma-separated visible GPU ordinals" )
    ; ( "--devices-per-process"
      , Arg.Set_int devices_per_process
      , "GPUs per process in the specified order (default: one)" )
    ; "--port", Arg.Set_int port, "Loopback coordinator port (default: automatic)"
    ; "--timeout-seconds", Arg.Set_int timeout, "Limit total job time (default: no limit)"
    ; "--", Arg.Rest (fun s -> command := s :: !command), "Command and arguments"
    ]
  in
  Arg.parse options (fun _ -> raise (Arg.Bad "Place -- before the command")) usage;
  if !port < 0 || !port > 65535 then invalid_arg "Invalid coordinator port";
  if !timeout < 0 then invalid_arg "Expected a nonnegative timeout";
  let ordinals =
    match !devices with
    | None -> invalid_arg "Specify --devices"
    | Some s ->
      String.split s ~on:','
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
  if !devices_per_process < 1 || List.length devices % !devices_per_process <> 0
  then invalid_arg "--devices-per-process must be positive and divide the device count";
  let groups = List.chunks_of devices ~length:!devices_per_process in
  let command = Array.of_list_rev !command in
  if Array.is_empty command then invalid_arg "Missing command";
  ~groups, ~command, ~port:!port, ~timeout:!timeout
;;

let coordinator_port requested =
  let socket = Unix.socket Unix.PF_INET Unix.SOCK_STREAM 0 in
  Exn.protect
    ~finally:(fun () -> Unix.close socket)
    ~f:(fun () ->
      (* Check explicit ports before any worker can contact another job's coordinator. *)
      (try Unix.bind socket (Unix.ADDR_INET (Unix.inet_addr_loopback, requested)) with
       | Unix.Unix_error (EADDRINUSE, _, _) ->
         invalid_arg "Coordinator port is already in use");
      match Unix.getsockname socket with
      | ADDR_INET (_, port) -> port
      | ADDR_UNIX _ -> assert false)
;;

let environment ~coordinator ~devices ~process_id ~num_processes =
  let bindings =
    [ "OPENXLA_COORDINATOR_ADDRESS", coordinator
    ; "OPENXLA_PROCESS_ID", Int.to_string process_id
    ; "OPENXLA_NUM_PROCESSES", Int.to_string num_processes
    ; "OPENXLA_LOCAL_DEVICE_COUNT", Int.to_string (List.length devices)
    ; "CUDA_VISIBLE_DEVICES", String.concat devices ~sep:","
    ]
  in
  let inherited =
    Array.to_list (Unix.environment ())
    |> List.filter ~f:(fun entry ->
      not
        (List.exists bindings ~f:(fun (name, _) ->
           String.is_prefix entry ~prefix:(name ^ "="))))
  in
  Array.of_list
    (List.map bindings ~f:(fun (name, value) -> name ^ "=" ^ value) @ inherited)
;;

let spawn ~env command =
  match Unix.fork () with
  | 0 ->
    (* Keep a shell wrapper and its children in one worker-owned process group. On
       failure, never unwind through the launcher's cleanup in this child. *)
    Exn.protect
      ~finally:(fun () -> Unix._exit 1)
      ~f:(fun () ->
        try
          ignore (Unix.setsid () : int);
          Unix.execvpe command.(0) command env
        with
        | Unix.Unix_error (err, _, arg) ->
          Stdlib.Printf.eprintf "openxla-run: %s: %s\n%!" arg (Unix.error_message err);
          1)
  | pid -> pid
;;

let kill pid =
  try Unix.kill pid Signal.sigkill with
  | Unix.Unix_error (ESRCH, _, _) -> ()
;;

let run (~groups, ~command, ~port, ~timeout) =
  let coordinator = "127.0.0.1:" ^ Int.to_string (coordinator_port port) in
  let workers = Hashtbl.create (module Int) in
  let interrupted = Atomic.make 0 in
  let signals =
    [ Signal.sigint; Signal.sigterm; Signal.sighup; Signal.sigquit; Signal.sigalrm ]
  in
  let trap handler =
    List.iter signals ~f:(fun signal -> Signal.Safe.set_signal signal handler)
  in
  let cleanup () =
    trap Signal.Signal_ignore;
    Hashtbl.iter_keys workers ~f:(fun pid ->
      (* The child may still be between fork and setsid. *)
      kill pid;
      kill (-pid));
    Hashtbl.iter_keys workers ~f:(fun pid ->
      ignore (Unix.waitpid [] pid : int * Unix.process_status))
  in
  Exn.protect ~finally:cleanup ~f:(fun () ->
    trap (Signal.Signal_handle (fun signal -> Atomic.set interrupted signal));
    if timeout > 0 then ignore (Unix.alarm timeout : int);
    let num_processes = List.length groups in
    List.iteri groups ~f:(fun process_id devices ->
      let env = environment ~coordinator ~devices ~process_id ~num_processes in
      let pid = spawn ~env command in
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
        match Unix.waitpid [ WNOHANG ] (-1) with
        | 0, _ ->
          Unix.sleepf 0.02;
          wait ()
        | exception Unix.Unix_error (EINTR, _, _) -> wait ()
        | pid, status ->
          let rank = Hashtbl.find_exn workers pid in
          Hashtbl.remove workers pid;
          kill (-pid);
          (match status with
           | WEXITED 0 -> wait ()
           | WEXITED code ->
             Stdlib.Printf.eprintf
               "openxla-run: process %d exited with status %d\n%!"
               rank
               code;
             code
           | WSIGNALED _ | WSTOPPED _ ->
             Stdlib.Printf.eprintf
               "openxla-run: process %d terminated by a signal\n%!"
               rank;
             1))
    in
    wait ())
;;

let () =
  Stdlib.exit
    (try run (parse ()) with
     | Invalid_argument message ->
       Stdlib.Printf.eprintf "openxla-run: %s\n%s\n%!" message usage;
       2
     | Unix.Unix_error (err, _, arg) ->
       Stdlib.Printf.eprintf "openxla-run: %s: %s\n%!" arg (Unix.error_message err);
       1)
;;
