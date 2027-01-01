open! Core
open! Ox_kernel

let check_replica ~replica ~replicas =
  if replica < 0 || replica >= replicas
  then raise_s [%message "Mesh: replica out of range" (replica : int) (replicas : int)]
;;

module Axis = struct
  type t =
    { name : string
    ; groups : int iarray iarray
    ; ranks : int iarray
    }
  [@@deriving compare, equal, hash, sexp_of, fields ~getters]

  let size t = Iarray.length t.groups.:(0)
  let replicas t = Iarray.length t.ranks

  let rank t ~replica =
    check_replica ~replica ~replicas:(replicas t);
    t.ranks.:(replica)
  ;;

  let create ~name ~size ~stride ~devices ~positions =
    (* Remove the axis from a row-major index to enumerate the other coordinates.
       Reinserting it at [rank] locates that member of the group. *)
    let groups =
      Iarray.init
        (Iarray.length devices / size)
        ~f:(fun group ->
          let prefix = group / stride in
          let suffix = group % stride in
          Iarray.init size ~f:(fun rank ->
            devices.:((((prefix * size) + rank) * stride) + suffix)))
    in
    let ranks = Iarray.map positions ~f:(fun position -> position / stride % size) in
    { name; groups; ranks }
  ;;
end

type t =
  { devices : int iarray
  ; axes : Axis.t iarray
  }
[@@deriving fields ~getters, equal]

let replicas t = Iarray.length t.devices

let create ~axes ~devices =
  let count = Iarray.length devices in
  if count = 0 || Iarray.is_empty axes
  then invalid_arg "Mesh: expected at least one axis and device";
  let names = Hash_set.create (module String) in
  let remaining =
    Iarray.fold axes ~init:count ~f:(fun remaining (name, size) ->
      if String.is_empty (String.strip name) then invalid_arg "Mesh: empty axis name";
      if Hash_set.mem names name
      then raise_s [%message "Mesh: duplicate axis" (name : string)];
      Hash_set.add names name;
      if size < 1 || remaining % size <> 0
      then
        raise_s
          [%message
            "Mesh: invalid axis size" (name : string) (size : int) (remaining : int)];
      remaining / size)
  in
  if remaining <> 1 then invalid_arg "Mesh: axis sizes do not cover the devices";
  let positions = Array.create ~len:count (-1) in
  Iarray.iteri devices ~f:(fun position replica ->
    check_replica ~replica ~replicas:count;
    if positions.(replica) <> -1
    then raise_s [%message "Mesh: duplicate replica" (replica : int)];
    positions.(replica) <- position);
  let positions = Iarray.of_array positions in
  let stride = ref count in
  let axes =
    Iarray.map axes ~f:(fun (name, size) ->
      stride := !stride / size;
      Axis.create ~name ~size ~stride:!stride ~devices ~positions)
  in
  { devices; axes }
;;

let axis t ~name =
  match Iarray.find t.axes ~f:(fun axis -> String.equal (Axis.name axis) name) with
  | Some axis -> axis
  | None -> raise_s [%message "Mesh: unknown axis" (name : string)]
;;

let coordinates t ~replica = Iarray.map t.axes ~f:(fun axis -> Axis.rank axis ~replica)

let replica t ~coordinates =
  if Iarray.length coordinates <> Iarray.length t.axes
  then invalid_arg "Mesh: expected one coordinate per axis";
  let position =
    Iarray.foldi t.axes ~init:0 ~f:(fun i position axis ->
      let coordinate = coordinates.:(i) in
      let size = Axis.size axis in
      if coordinate < 0 || coordinate >= size
      then
        raise_s
          [%message
            "Mesh: coordinate out of range"
              ~axis:(Axis.name axis : string)
              (coordinate : int)
              (size : int)];
      (position * size) + coordinate)
  in
  t.devices.:(position)
;;
