open! Core
open! Ox_kernel
open! Fox_core

let tensor_of_buffer (buffer @ local) ~shape =
  match Shape.type_ shape with
  | T Float ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.float64
    |> Tensor.Private.of_float_bigarray
    |> Tensor.of_typed
  | T Bfloat16 ->
    Openxla.Buffer.to_bf16_bits buffer
    |> Tensor.Private.of_bfloat16_bigarray
    |> Tensor.of_typed
  | T Float32 ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.float32
    |> Tensor.Private.of_float32_bigarray
    |> Tensor.of_typed
  | T Bool ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.char
    |> Tensor.Private.of_char_bigarray
    |> Tensor.of_typed
  | T Int64 ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.int64
    |> Tensor.Private.of_int64_bigarray
    |> Tensor.of_typed
;;

let buffer_of_tensor client ~device (Tensor.T tensor) : Openxla.Buffer.t @ unique =
  let module B = Openxla.Buffer in
  match Tensor.Typed.type_ tensor with
  | Float -> B.of_bigarray ~device client (Tensor.Private.to_bigarray tensor)
  | Bfloat16 -> B.of_bf16_bits ~device client (Tensor.Private.to_bfloat16_bigarray tensor)
  | Float32 -> B.of_bigarray ~device client (Tensor.Private.to_float32_bigarray tensor)
  | Bool -> B.of_bigarray ~device client (Tensor.Private.to_char_bigarray tensor)
  | Int64 -> B.of_bigarray ~device client (Tensor.Private.to_int64_bigarray tensor)
;;

module Transfers = struct
  type t =
    { mutable uploads : int
    ; mutable downloads : int
    ; mutable uploaded_elements : int
    ; mutable downloaded_elements : int
    ; mutable donations : int
    ; mutable last_upload : Time_ns.Span.t option [@sexp.option]
    }
  [@@deriving fields ~getters, sexp_of]

  let create ?(measure_uploads = false) () =
    { uploads = 0
    ; downloads = 0
    ; uploaded_elements = 0
    ; downloaded_elements = 0
    ; donations = 0
    ; last_upload = Option.some_if measure_uploads Time_ns.Span.zero
    }
  ;;

  let elements shape = Iarray.fold (Shape.dims shape) ~init:1 ~f:( * )

  let upload t shape =
    t.uploads <- t.uploads + 1;
    t.uploaded_elements <- t.uploaded_elements + elements shape
  ;;

  let record_download (t @ local) ~shape =
    t.downloads <- t.downloads + 1;
    t.downloaded_elements <- t.downloaded_elements + elements shape
  ;;

  let record_donation (t @ local) (buffer @ local) =
    if Option.is_some (Openxla.Buffer.donated_parameter buffer)
    then t.donations <- t.donations + 1
  ;;

  let download (t @ local) ~shape (buffer @ local) =
    let tensor = tensor_of_buffer buffer ~shape in
    record_download t ~shape;
    tensor
  ;;
end

module Device = struct
  type state =
    | Live of Openxla.Buffer.t @@ many
    | Donated
    | Released

  type t =
    { client : Openxla.Client.t
    ; device : int
    ; state : state Unique.Ref.t
    ; shape : Shape.t @@ global
    ; transfers : Transfers.t
    ; mutable max_index : int option
    }

  let unavailable = function
    | Released -> invalid_arg "Fox: device value has been released"
    | Donated -> invalid_arg "Fox: device value has been donated"
    | Live _ -> assert false
  ;;

  let retain (t @ local) : Openxla.Buffer.t @ unique =
    match Unique.Ref.exchange t.state Released with
    | Live b ->
      (match Openxla.Buffer.retain (borrow_ b) with
       | borrowed ->
         Unique.Ref.set t.state (Live b);
         borrowed
       | exception exn ->
         Unique.Ref.set t.state (Live b);
         raise exn)
    | Donated ->
      Unique.Ref.set t.state Donated;
      unavailable Donated
    | Released -> unavailable Released
  ;;

  let consume t ~donate =
    let state =
      match donate with
      | true -> Donated
      | false -> Released
    in
    match Unique.Ref.exchange t.state state with
    | Live b ->
      t.max_index <- None;
      Openxla.Buffer.release b
    | Donated ->
      Unique.Ref.set t.state Donated;
      if donate then unavailable Donated
    | Released ->
      Unique.Ref.set t.state Released;
      if donate then unavailable Released
  ;;

  let backend =
    Value.Private.Backend.create
      ~shape:(fun t -> t.shape)
      ~download:(fun t ->
        Openxla.Buffer.with_release
          (retain t)
          (Transfers.download t.transfers ~shape:t.shape) [@nontail])
  ;;

  let get = Value.Private.buffer backend

  let create ?max_index client ~device ~shape ~transfers (buffer @ unique) =
    let state = Unique.Ref.make (Live buffer) in
    Value.Private.of_buffer backend { client; device; state; shape; transfers; max_index }
  ;;
end

(* One CPU client serves every compilation. A client owns a thread pool sized to the
   host's core count that is only released when the GC finalizes it, so creating one per
   compilation accumulates threads (thousands on a many-core host) between collections. *)
let default_client = lazy (Openxla.Client.cpu ())

let client_or_default = function
  | None -> Lazy.force default_client
  | Some client -> client
;;

let release value = Option.iter (Device.get value) ~f:(Device.consume ~donate:false)
let is_device value = Option.is_some (Device.get value)

let with_buffer value ~(f @ local once) =
  match Device.get value with
  | None ->
    Value.Private.check_concrete value;
    None
  | Some ({ transfers; shape; _ } as device) ->
    let record_download () = Transfers.record_download transfers ~shape in
    Some
      (Openxla.Buffer.with_release (Device.retain device) (fun buffer ->
         f buffer ~record_download))
;;

(* The worker owns a separate handle and separate mutable counters for every device leaf.
   The scheduler folds the counts back once the worker has stopped reading. *)
let snapshot tree =
  let cleanups = ref [] in
  let finish_all () =
    let jobs = !cleanups in
    cleanups := [];
    List.iter jobs ~f:(fun finish -> finish ())
  in
  let capture value =
    match Device.get value with
    | None ->
      Value.to_tensor_exn value
      |> Tensor.Private.copy_if_small ~max_bytes:Int.max_value
      |> Option.value_exn
      |> Value.of_tensor
    | Some original ->
      let counts = Transfers.create () in
      let copy =
        Device.create
          original.client
          ~device:original.device
          ~shape:original.shape
          ~transfers:counts
          (Device.retain original)
      in
      let totals = original.transfers in
      let finish () =
        release copy;
        totals.downloads <- totals.downloads + counts.downloads;
        totals.downloaded_elements
        <- totals.downloaded_elements + counts.downloaded_elements
      in
      cleanups := finish :: !cleanups;
      copy
  in
  match Value_tree.map tree ~f:capture with
  | tree -> ~tree, ~release:finish_all
  | exception exn ->
    finish_all ();
    raise exn
;;

let indices_in_bounds value ~size =
  Option.exists (Device.get value) ~f:(fun owner ->
    Option.exists owner.max_index ~f:(fun maximum -> maximum < size))
;;

let blit_to_tensor value ~dst:(Tensor.T tensor) =
  let owner =
    match Device.get value with
    | Some owner -> owner
    | None -> invalid_arg "Fox: blit_to_tensor requires a device value"
  in
  Openxla.Buffer.with_release (Device.retain owner) (fun buffer ->
    let module B = Openxla.Buffer in
    match Tensor.Typed.type_ tensor with
    | Float -> B.blit_to_bigarray buffer ~dst:(Tensor.Private.to_bigarray tensor)
    | Bfloat16 ->
      B.blit_to_bf16_bits buffer ~dst:(Tensor.Private.to_bfloat16_bigarray tensor)
    | Float32 ->
      B.blit_to_bigarray buffer ~dst:(Tensor.Private.to_float32_bigarray tensor)
    | Bool -> B.blit_to_bigarray buffer ~dst:(Tensor.Private.to_char_bigarray tensor)
    | Int64 -> B.blit_to_bigarray buffer ~dst:(Tensor.Private.to_int64_bigarray tensor));
  Transfers.record_download owner.transfers ~shape:owner.shape
;;

let block_until_ready value =
  Option.iter (Device.get value) ~f:(fun device ->
    Openxla.Buffer.with_release (Device.retain device) Openxla.Buffer.await_ready)
;;

(* The bindings report buffer sizes to the GC. Reserve a forced collection for resource
   exhaustion, and only retry operations that can safely be repeated. *)
let retry_allocation (f : unit -> 'a @ unique) : 'a @ unique =
  match f () with
  | exception Openxla.Error message
    when String.is_prefix message ~prefix:"RESOURCE_EXHAUSTED:" ->
    Gc.full_major ();
    f ()
  | x -> x
;;

let local_owner ~client ~device value =
  match Device.get value with
  | None -> None
  | Some owner as found ->
    if not (phys_equal client owner.client)
    then invalid_arg "Fox: device value belongs to a different OpenXLA client";
    if device <> owner.device
    then
      invalid_arg
        [%string "Fox: expected local device %{device#Int}, got %{owner.device#Int}"];
    found
;;

let check_placement ~client ~device value =
  ignore (local_owner ~client ~device value : Device.t option)
;;

let prepare client ~device ~transfers value : Openxla.Buffer.t @ unique =
  match local_owner ~client ~device value with
  | Some owner -> Device.retain owner
  | None ->
    let tensor = Value.to_tensor_exn value in
    let buffer = buffer_of_tensor client ~device tensor in
    Transfers.upload transfers (Value.shape value);
    buffer
;;

(* A maximum proves an index bound only when every entry is nonnegative. Check the
   full-width value before narrowing, so even Int64.min_value cannot wrap to zero. The
   empty tensor satisfies every bound, including zero. *)
let max_index tensor =
  let maximum = ref (-1) in
  let limit = I64.of_int Int.max_value in
  Tensor.Typed.I64.iter (Tensor.to_typed_exn Int64 tensor) ~f:(fun i ->
    if I64.O.(i < #0L || i >= limit)
    then maximum := Int.max_value
    else maximum := Int.max !maximum (I64.to_int_trunc i));
  Option.some_if (!maximum < Int.max_value) !maximum
;;

let snapshot_indices value =
  match Device.get value with
  | Some owner -> value, owner.max_index
  | None when Type.Packed.equal (Value.type_ value) (T Int64) ->
    (* Bound the copying and scanning cost for large uploads. The private snapshot gives
       the summary and every upload attempt the same bytes. *)
    (match
       Tensor.Private.copy_if_small (Value.to_tensor_exn value) ~max_bytes:1_048_576
     with
     | Some tensor -> Value.of_tensor tensor, max_index tensor
     | None -> value, None)
  | None -> value, None
;;

let device_put ?client ?(device = 0) ?(transfers = Transfers.create ()) value =
  let client = client_or_default client in
  let value, max_index = snapshot_indices value in
  let buffer = retry_allocation (fun () -> prepare client ~device ~transfers value) in
  Device.create ?max_index client ~device ~shape:(Value.shape value) ~transfers buffer
;;

let upload_time () = Or_error.ok_exn Core_unix.Clock.gettime Monotonic

(* Prepare every argument before relinquishing any owner. Retaining an input keeps
   ordinary values live. For donated values the remaining handle belongs to the execution,
   so PJRT can reuse storage unless another owner still needs it. *)
let arguments client ~device ~(transfers : Transfers.t) values =
  let start = Option.map transfers.last_upload ~f:(fun _ -> upload_time ()) in
  let rec loop (wait @ local) = function
    | [] ->
      (match start with
       | None -> ()
       | Some start ->
         wait ();
         let elapsed = Int63.(upload_time () - start) in
         transfers.last_upload <- Some (Time_ns.Span.of_int63_ns elapsed));
      ([] : Openxla.Executable.argument list @ unique)
    | value :: rest ->
      let buffer = prepare client ~device ~transfers value in
      (* In profiling mode, submit every copy before waiting on the new buffers. A failed
         wait follows the same cleanup path as a failed upload. *)
      (match
         if Option.is_some start && not (is_device value)
         then (
           let b = borrow_ buffer in
           loop
             (fun () ->
               Openxla.Buffer.await_ready b;
               wait ())
             rest)
         else loop wait rest
       with
       | tail -> Openxla.Executable.Donate buffer :: tail
       | exception exn ->
         Openxla.Buffer.release buffer;
         raise exn)
  in
  loop ignore values
;;

(* A device check can reject an entire batch after PJRT consumed its donors. Record the
   same aliases when discarding the results as when handing them to the caller. *)
let rec release_buffers ~transfers (buffers @ unique) =
  match buffers with
  | [] -> ()
  | b :: rest ->
    Transfers.record_donation transfers (borrow_ b);
    Openxla.Buffer.release b;
    release_buffers ~transfers rest
;;

(* Borrow the last buffer before creating device owners or downloading any results. Its
   position in the tuple keeps the output indices used by donation unchanged. *)
let rec validate_last ~transfers ~shape ~kind (buffers @ local) =
  match buffers with
  | [] -> invalid_arg "Fox: missing device check"
  | [ flag ] -> Device_check.validate_exn kind (Transfers.download transfers ~shape flag)
  | _ :: rest -> validate_last ~transfers ~shape ~kind rest
;;

let results client ~device ~transfers ~result ~shapes ~check (buffers @ unique) =
  let check_index = if Option.is_some check then Iarray.length shapes - 1 else -1 in
  let download shape (buffer @ unique) =
    Openxla.Buffer.with_release buffer (Transfers.download transfers ~shape) [@nontail]
  in
  let rec loop i acc (buffers @ unique) =
    match buffers with
    | [] -> List.rev acc
    | b :: rest ->
      let shape = Iarray.get shapes i in
      (match
         if i = check_index
         then (
           Openxla.Buffer.release b;
           acc)
         else (
           Transfers.record_donation transfers (borrow_ b);
           let value =
             match result with
             | `Host -> Value.of_tensor (download shape b)
             | `Device -> Device.create client ~device ~shape ~transfers b
           in
           value :: acc)
       with
       | acc -> loop (i + 1) acc rest
       | exception exn ->
         release_buffers ~transfers rest;
         List.iter acc ~f:release;
         raise exn)
  in
  (* The check covers every replica. Read it once per process. *)
  match check with
  | Some kind when device = 0 ->
    (match
       validate_last ~transfers ~shape:shapes.:(check_index) ~kind (borrow_ buffers)
     with
     | () -> loop 0 [] buffers
     | exception exn ->
       release_buffers ~transfers buffers;
       raise exn)
  | None | Some _ -> loop 0 [] buffers
;;

let owners inputs ~donors =
  let owner input =
    match Device.get input with
    | Some owner -> owner
    | None -> invalid_arg "Fox: donation requires a device value"
  in
  match donors with
  | [] -> []
  | [ i ] -> [ owner (List.nth_exn inputs i) ]
  | _ :: _ :: _ ->
    let inputs = Iarray.of_list inputs in
    List.map donors ~f:(fun i -> owner inputs.:(i))
;;

(* Host downloads and device checks both require the result before the call returns. Apply
   the same rule to local and replicated execution. *)
let effective_dispatch ~dispatch ~result ~check =
  match dispatch, result with
  | `Blocking, (`Host | `Device) | `Async, `Host -> `Blocking
  | `Async, `Device ->
    (match check with
     | None -> `Async
     | Some _ -> `Blocking)
;;

let compile ?client ?(dispatch = `Blocking) ~out_shapes ~check ~donors computation =
  let client = client_or_default client in
  let executable = Openxla.Executable.compile client computation in
  let shapes = Iarray.of_list out_shapes in
  fun ~transfers ~result inputs consts ->
    let donors = owners inputs ~donors in
    let prepare () : Openxla.Executable.argument list @ unique =
      let args = arguments client ~device:0 ~transfers (inputs @ consts) in
      List.iter donors ~f:(Device.consume ~donate:true);
      args
    in
    (* A failed execution may already have consumed its donors. With explicit donation
       only preparation can be safely retried. *)
    let run (args @ unique) : Openxla.Buffer.t list @ unique =
      match effective_dispatch ~dispatch ~result ~check with
      | `Async -> Openxla.Executable.run_donating_async executable args
      | `Blocking -> Openxla.Executable.run_donating executable args
    in
    let buffers =
      match donors with
      | [] -> retry_allocation (fun () -> run (prepare ()))
      | _ :: _ -> run (retry_allocation prepare)
    in
    results client ~device:0 ~transfers ~result ~shapes ~check buffers
;;

(* The outer list is in local PJRT device order. Prepare all replicas before relinquishing
   a single owner. A failed upload on the last device must leave the first device's input
   usable. *)
let replicated_arguments client ~transfers ~donors ~inputs ~consts =
  let rec release_arguments (args @ unique) =
    match args with
    | [] -> ()
    | Openxla.Executable.Donate buffer :: tail ->
      Openxla.Buffer.release buffer;
      release_arguments tail
    | Borrow _ :: tail -> release_arguments tail
  in
  let start = Option.map (Transfers.last_upload transfers) ~f:(fun _ -> upload_time ()) in
  let rec loop device =
    if device = Iarray.length inputs
    then (
      Option.iter start ~f:(fun start ->
        let elapsed = Int63.(upload_time () - start) in
        transfers.last_upload <- Some (Time_ns.Span.of_int63_ns elapsed));
      List.iter donors ~f:(Device.consume ~donate:true);
      ([] : Openxla.Executable.argument list list @ unique))
    else (
      let values = inputs.:(device) @ consts.:(device) in
      let args = arguments client ~device ~transfers values in
      match loop (device + 1) with
      | tail -> args :: tail
      | exception exn ->
        release_arguments args;
        raise exn)
  in
  loop 0
;;

let replicated_results client ~transfers ~result ~shapes ~check (buffers @ unique) =
  let rec release_rows (rows @ unique) =
    match rows with
    | [] -> ()
    | row :: rest ->
      release_buffers ~transfers row;
      release_rows rest
  in
  let rec loop device acc (rows @ unique) =
    match rows with
    | [] -> Iarray.of_list_rev acc
    | row :: rest ->
      (match results client ~device ~transfers ~result ~shapes ~check row with
       | values -> loop (device + 1) (values :: acc) rest
       | exception exn ->
         release_rows rest;
         List.iter acc ~f:(List.iter ~f:release);
         raise exn)
  in
  loop 0 [] buffers
;;

let compile_replicated ~client ~dispatch ~out_shapes ~check ~donors computation =
  let executable = Openxla.Executable.compile_replicated client computation in
  let shapes = Iarray.of_list out_shapes in
  fun ~transfers ~result ~inputs ~consts ->
    let donors =
      Iarray.to_list inputs |> List.concat_map ~f:(fun row -> owners row ~donors)
    in
    (* Retrying an execution on just one process could issue a collective that its peers
       will never reach. Only allocation during preparation may retry. *)
    let args =
      retry_allocation (fun () ->
        replicated_arguments client ~transfers ~donors ~inputs ~consts)
    in
    let buffers =
      match effective_dispatch ~dispatch ~result ~check with
      | `Async -> Openxla.Executable.run_replicated_donating_async executable args
      | `Blocking -> Openxla.Executable.run_replicated_donating executable args
    in
    replicated_results client ~transfers ~result ~shapes ~check buffers
;;
