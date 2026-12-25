open! Core
open! Fox_core

let tensor_of_buffer (buffer @ local) ~shape =
  match Shape.type_ shape with
  | T Float ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.float64
    |> Tensor.Private.of_float_bigarray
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
    }
  [@@deriving fields ~getters, sexp_of]

  let create () =
    { uploads = 0
    ; downloads = 0
    ; uploaded_elements = 0
    ; downloaded_elements = 0
    ; donations = 0
    }
  ;;

  let elements shape = Iarray.fold (Shape.dims shape) ~init:1 ~f:( * )

  let upload t shape =
    t.uploads <- t.uploads + 1;
    t.uploaded_elements <- t.uploaded_elements + elements shape
  ;;

  let download t ~shape (buffer @ local) =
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
    }

  type Value.Private.buffer += Xla of t

  let get value =
    match Value.Private.buffer value with
    | None -> None
    | Some (Xla t) -> Some t
    | Some _ -> invalid_arg "Fox: incompatible device backend"
  ;;

  let unavailable = function
    | Released -> invalid_arg "Fox: device value has been released"
    | Donated -> invalid_arg "Fox: device value has been donated"
    | Live _ -> assert false
  ;;

  let retain t : Openxla.Buffer.t @ unique =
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
    | Live b -> Openxla.Buffer.release b
    | Donated ->
      Unique.Ref.set t.state Donated;
      if donate then unavailable Donated
    | Released ->
      Unique.Ref.set t.state Released;
      if donate then unavailable Released
  ;;

  let create client ~shape ~transfers (buffer @ unique) =
    let state = Unique.Ref.make (Live buffer) in
    let t = { client; state } in
    let download () =
      Openxla.Buffer.with_release (retain t) (Transfers.download transfers ~shape)
    in
    Value.Private.of_buffer ~shape ~buffer:(Xla t) ~download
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

(* The binding charges native buffer sizes to the OCaml GC. Device allocators can still
   run short before a major cycle finishes. Collect after 128 MiB of growth above the last
   live set, so a large stable model does not force a GC per step. *)
let pressure_check client =
  match Openxla.Client.bytes_in_use client with
  | None -> Fn.ignore
  | Some _ ->
    let live = ref 0L in
    fun () ->
      (match Openxla.Client.bytes_in_use client with
       | None -> ()
       | Some used ->
         if Int64.(used - !live >= 134_217_728L)
         then (
           Gc.full_major ();
           live := Option.value (Openxla.Client.bytes_in_use client) ~default:used)
         else live := Int64.min used !live)
;;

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

let device_put ?client ?(transfers = Transfers.create ()) value =
  let client = client_or_default client in
  let buffer = retry_allocation (fun () -> prepare client ~transfers value) in
  Device.create client ~shape:(Value.shape value) ~transfers buffer
;;

(* Prepare every argument before relinquishing any owner. Retaining an input keeps
   ordinary values live. For donated values the remaining handle belongs to the execution,
   so PJRT can reuse storage unless another owner still needs it. *)
let arguments client ~transfers values ~donors =
  let rec loop = function
    | [] ->
      List.iter donors ~f:(Device.consume ~donate:true);
      ([] : Openxla.Executable.argument list @ unique)
    | value :: rest ->
      let buffer = prepare client ~transfers value in
      (match loop rest with
       | tail -> Openxla.Executable.Donate buffer :: tail
       | exception exn ->
         Openxla.Buffer.release buffer;
         raise exn)
  in
  loop values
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
    Openxla.Buffer.with_release buffer (Transfers.download transfers ~shape)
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

let compile ?client ~out_shapes ~checked ~donors computation =
  let client = client_or_default client in
  let executable = Openxla.Executable.compile client computation in
  let shapes = Iarray.of_list out_shapes in
  let check_pressure = pressure_check client in
  fun ~transfers ~result inputs consts ->
    check_pressure ();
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
    let buffers =
      match donors with
      | [] ->
        retry_allocation (fun () ->
          Openxla.Executable.run_donating executable (prepare ()))
      | _ -> Openxla.Executable.run_donating executable (retry_allocation prepare)
    in
    results client ~transfers ~result ~shapes ~checked buffers
;;
