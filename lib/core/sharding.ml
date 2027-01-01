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

let replicated_axes t =
  Iarray.filter (Mesh.axes t.mesh) ~f:(fun axis ->
    not (Iarray.mem t.axes (Some axis) ~equal:(Option.equal Mesh.Axis.equal)))
;;

let is_primary t ~replica =
  check_replica t replica;
  Iarray.for_all (replicated_axes t) ~f:(fun axis -> Mesh.Axis.rank axis ~replica = 0)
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

module Tree = struct
  type layout = t

  type t =
    | Leaf of layout
    | Node of t String.Map.t

  let leaf layout = Leaf layout
  let node fields = Node (String.Map.of_alist_exn fields)
  let pair ~fst ~snd = node [ "fst", fst; "snd", snd ]

  let rec definition t ~shape =
    match t with
    | Leaf layout -> Value_tree.Def.leaf_of_shape (shape layout)
    | Node fields ->
      Value_tree.Def.node (Map.map fields ~f:(fun child -> definition child ~shape))
  ;;

  let global_def t = definition t ~shape:global
  let local_def t = definition t ~shape:local_shape

  let leaves t =
    let rec prepend t ~reversed acc =
      match t with
      | Leaf layout -> (~path:(List.rev reversed), ~layout) :: acc
      | Node fields ->
        Map.fold_right fields ~init:acc ~f:(fun ~key ~data acc ->
          prepend data ~reversed:(key :: reversed) acc)
    in
    prepend t ~reversed:[] []
  ;;

  let check_mesh t ~mesh =
    List.iter (leaves t) ~f:(fun (~path, ~layout) ->
      if not (Mesh.equal layout.mesh mesh)
      then
        raise_s
          [%message "Sharding: leaf belongs to a different mesh" (path : string list)])
  ;;

  let check_def ~expected ~actual =
    if Value_tree.Def.compare expected actual <> 0
    then
      raise_s
        [%message
          "Sharding: unexpected tensor tree"
            (expected : Value_tree.Def.t)
            (actual : Value_tree.Def.t)]
  ;;

  let check_local t actual = check_def ~expected:(local_def t) ~actual

  let partition t ~replica values =
    check_def ~expected:(global_def t) ~actual:(Value_tree.to_def values);
    List.map2_exn
      (leaves t)
      (Value_tree.flatten values)
      ~f:(fun (~path:_, ~layout) value ->
        Value.to_tensor_exn value |> partition layout ~replica |> Value.of_tensor)
    |> Value_tree.unflatten ~def:(local_def t)
  ;;
end
