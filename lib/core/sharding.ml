open! Core
open! Ox_kernel

type t =
  { mesh : Mesh.t
  ; axes : Mesh.Axis.t option iarray
  ; global : Shape.t
  ; padded : Shape.t
  ; local_shape : Shape.t
  }
[@@deriving fields ~getters]

let create ?(padding = `Exact) mesh ~(global : Shape.t) ~axes =
  if Iarray.length global.dims <> Iarray.length axes
  then invalid_arg "Sharding: expected one axis specification per tensor dimension";
  let used = Hash_set.create (module String) in
  let axes =
    Iarray.map axes ~f:(fun axis ->
      Option.map axis ~f:(fun name ->
        if Hash_set.mem used name
        then raise_s [%message "Sharding: repeated axis" (name : string)];
        Hash_set.add used name;
        Mesh.axis mesh ~name))
  in
  let parts i = Option.value_map axes.:(i) ~default:1 ~f:Mesh.Axis.size in
  let dims =
    Iarray.mapi global.dims ~f:(fun dim extent ->
      if extent < 0 then invalid_arg "Sharding: negative extent";
      let size = parts dim in
      match extent % size, padding with
      | 0, _ -> extent / size
      | _, `Zero ->
        let local_size = (extent / size) + 1 in
        if local_size > Int.max_value / size
        then invalid_arg "Sharding: padded extent overflows";
        local_size
      | _, `Exact ->
        raise_s
          [%message
            "Sharding: dimension is not divisible by axis size"
              (dim : int)
              (extent : int)
              (size : int)])
  in
  let local_shape = { global with dims } in
  let padded = { global with dims = Iarray.mapi dims ~f:(fun i d -> d * parts i) } in
  { mesh; axes; global; padded; local_shape }
;;

type slice =
  { offsets : int iarray
  ; lengths : int iarray
  }
[@@deriving sexp_of]

let check_replica t replica =
  if replica < 0 || replica >= Mesh.replicas t.mesh
  then raise_s [%message "Sharding: replica out of range" (replica : int)]
;;

let slice t ~replica =
  check_replica t replica;
  let offsets =
    Iarray.mapi t.axes ~f:(fun i -> function
      | None -> 0
      | Some axis ->
        let start = Mesh.Axis.rank axis ~replica * t.local_shape.dims.:(i) in
        Int.min start t.global.dims.:(i))
  in
  let lengths =
    Iarray.mapi offsets ~f:(fun i offset ->
      Int.min t.local_shape.dims.:(i) (t.global.dims.:(i) - offset))
  in
  { offsets; lengths }
;;

let is_primary t ~replica =
  check_replica t replica;
  Iarray.for_all (Mesh.axes t.mesh) ~f:(fun axis ->
    Mesh.Axis.rank axis ~replica = 0
    || Iarray.mem t.axes (Some axis) ~equal:(Option.equal Mesh.Axis.equal))
;;

let partition t ~replica x =
  let actual = Tensor.shape x in
  if not (Shape.equal t.global actual)
  then
    raise_s
      [%message
        "Sharding: unexpected global tensor"
          ~expected:(t.global : Shape.t)
          (actual : Shape.t)];
  let { offsets; lengths } = slice t ~replica in
  let part =
    Iarray.foldi offsets ~init:x ~f:(fun dim x start ->
      if lengths.:(dim) = t.global.dims.:(dim)
      then x
      else Tensor.slice x ~dim ~start ~stop:(start + lengths.:(dim)))
  in
  let padding =
    Iarray.mapi lengths ~f:(fun i length ->
      ~before:0, ~after:(t.local_shape.dims.:(i) - length))
  in
  Tensor.pad part ~padding
;;
