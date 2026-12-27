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

let buffer_of_tensor client (Tensor.T tensor) : Openxla.Buffer.t @ unique =
  match Tensor.Typed.type_ tensor with
  | Float -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_bigarray tensor)
  | Bfloat16 ->
    Openxla.Buffer.of_bf16_bits client (Tensor.Private.to_bfloat16_bigarray tensor)
  | Float32 ->
    Openxla.Buffer.of_bigarray client (Tensor.Private.to_float32_bigarray tensor)
  | Bool -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_char_bigarray tensor)
  | Int64 -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_int64_bigarray tensor)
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

  let download (t @ local) ~shape (buffer @ local) =
    let tensor = tensor_of_buffer buffer ~shape in
    t.downloads <- t.downloads + 1;
    t.downloaded_elements <- t.downloaded_elements + elements shape;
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

  let create ?max_index client ~shape ~transfers (buffer @ unique) =
    let state = Unique.Ref.make (Live buffer) in
    Value.Private.of_buffer backend { client; state; shape; transfers; max_index }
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

let indices_in_bounds value ~size =
  Option.exists (Device.get value) ~f:(fun owner ->
    Option.exists owner.max_index ~f:(fun maximum -> maximum < size))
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

let prepare client ~transfers value : Openxla.Buffer.t @ unique =
  match Device.get value with
  | Some device ->
    if not (phys_equal client device.client)
    then invalid_arg "Fox: device value belongs to a different OpenXLA client";
    Device.retain device
  | None ->
    let tensor = Value.to_tensor_exn value in
    let buffer = buffer_of_tensor client tensor in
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
  match Device.get value, Value.type_ value with
  | Some owner, _ -> value, owner.max_index
  | None, T Int64 ->
    (* Bound the copying and scanning cost for large uploads. The private snapshot gives
       the summary and every upload attempt the same bytes. *)
    (match
       Tensor.Private.copy_if_small (Value.to_tensor_exn value) ~max_bytes:1_048_576
     with
     | Some tensor -> Value.of_tensor tensor, max_index tensor
     | None -> value, None)
  | None, _ -> value, None
;;

let device_put ?client ?(transfers = Transfers.create ()) value =
  let client = client_or_default client in
  let value, max_index = snapshot_indices value in
  let buffer = retry_allocation (fun () -> prepare client ~transfers value) in
  Device.create ?max_index client ~shape:(Value.shape value) ~transfers buffer
;;

let upload_time () = Or_error.ok_exn Core_unix.Clock.gettime Monotonic

(* Prepare every argument before relinquishing any owner. Retaining an input keeps
   ordinary values live. For donated values the remaining handle belongs to the execution,
   so PJRT can reuse storage unless another owner still needs it. *)
let arguments client ~(transfers : Transfers.t) values ~donors =
  let start = Option.map transfers.last_upload ~f:(fun _ -> upload_time ()) in
  let rec loop (wait @ local) = function
    | [] ->
      (match start with
       | None -> ()
       | Some start ->
         wait ();
         let elapsed = Int63.(upload_time () - start) in
         transfers.last_upload <- Some (Time_ns.Span.of_int63_ns elapsed));
      List.iter donors ~f:(Device.consume ~donate:true);
      ([] : Openxla.Executable.argument list @ unique)
    | value :: rest ->
      let buffer = prepare client ~transfers value in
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

let rec release_buffers (buffers @ unique) =
  match buffers with
  | [] -> ()
  | b :: rest ->
    Openxla.Buffer.release b;
    release_buffers rest
;;

let results client ~transfers ~result ~shapes ~checked (buffers @ unique) =
  let download shape (buffer @ unique) =
    Openxla.Buffer.with_release buffer (Transfers.download transfers ~shape) [@nontail]
  in
  let rec loop i acc (buffers @ unique) =
    match buffers with
    | [] -> List.rev acc
    | b :: rest ->
      let shape = Iarray.get shapes i in
      (match
         if checked && i = Iarray.length shapes - 1
         then (
           if not (Tensor.item_exn Bool (download shape b))
           then invalid_arg "Fox: index out of bounds";
           acc)
         else (
           if Option.is_some (Openxla.Buffer.donated_parameter (borrow_ b))
           then transfers.donations <- transfers.donations + 1;
           let value =
             match result with
             | `Host -> Value.of_tensor (download shape b)
             | `Device -> Device.create client ~shape ~transfers b
           in
           value :: acc)
       with
       | acc -> loop (i + 1) acc rest
       | exception exn ->
         release_buffers rest;
         List.iter acc ~f:release;
         raise exn)
  in
  loop 0 [] buffers
;;

let compile ?client ?(dispatch = `Blocking) ~out_shapes ~checked ~donors computation =
  let client = client_or_default client in
  let executable = Openxla.Executable.compile client computation in
  let shapes = Iarray.of_list out_shapes in
  fun ~transfers ~result inputs consts ->
    let donors =
      List.map donors ~f:(fun i ->
        match Device.get (List.nth_exn inputs i) with
        | Some d -> d
        | None -> invalid_arg "Fox: donation requires a device value")
    in
    let prepare () : Openxla.Executable.argument list @ unique =
      arguments client ~transfers (inputs @ consts) ~donors
    in
    (* A failed execution may already have consumed its donors. With explicit donation
       only preparation can be safely retried. *)
    let run (args @ unique) : Openxla.Buffer.t list @ unique =
      match dispatch, result with
      | `Async, `Device when not checked ->
        Openxla.Executable.run_donating_async executable args
      | _ -> Openxla.Executable.run_donating executable args
    in
    let buffers =
      match donors with
      | [] -> retry_allocation (fun () -> run (prepare ()))
      | _ -> run (retry_allocation prepare)
    in
    results client ~transfers ~result ~shapes ~checked buffers
;;
