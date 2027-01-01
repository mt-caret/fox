open! Core
open! Ox_kernel
open! Fox_core
module Layout = Sharding.Tree

(* File names use numeric indices. Paths in the logical tree are data, never filenames. *)
type piece =
  { replica : int
  ; offsets : int iarray
  ; lengths : int iarray
  }
[@@deriving equal, sexp]

type leaf =
  { path : string list
  ; split : string option iarray
  ; pieces : piece list
  }
[@@deriving equal, sexp]

type t =
  { version : int
  ; step : int
  ; seed : int
  ; tree : Sexp.t
  ; axes : (string * int) iarray
  ; devices : int iarray
  ; leaves : leaf list
  }
[@@deriving sexp]

let version = 1
let tree layout = Value_tree.Def.sexp_of_t (Layout.global_def layout)

let mesh layout =
  match Layout.leaves layout with
  | [] -> invalid_arg "Fox_checkpoint.Sharded: expected at least one tensor"
  | (~path:_, ~layout:first) :: _ ->
    let mesh = Sharding.mesh first in
    Layout.check_mesh layout ~mesh;
    mesh
;;

let leaf ~path layout =
  let split = Iarray.map (Sharding.axes layout) ~f:(Option.map ~f:Mesh.Axis.name) in
  let pieces =
    List.init (Mesh.replicas (Sharding.mesh layout)) ~f:Fn.id
    |> List.filter_map ~f:(fun replica ->
      if not (Sharding.is_primary layout ~replica)
      then None
      else (
        let { Sharding.offsets; lengths } = Sharding.slice layout ~replica in
        if Iarray.mem lengths 0 ~equal:Int.equal
        then None
        else Some { replica; offsets; lengths }))
  in
  { path; split; pieces }
;;

let create layout ~step ~seed =
  let mesh = mesh layout in
  let axes =
    Iarray.map (Mesh.axes mesh) ~f:(fun axis -> Mesh.Axis.name axis, Mesh.Axis.size axis)
  in
  let leaves =
    List.map (Layout.leaves layout) ~f:(fun (~path, ~layout) -> leaf ~path layout)
  in
  { version; step; seed; tree = tree layout; axes; devices = Mesh.devices mesh; leaves }
;;

(* Check names, global shapes and dtypes against the caller's expected model. Reconstruct
   the source partition to check ordering, bounds and exact coverage before reading data. *)
let validate t ~layout =
  if t.version <> version
  then raise_s [%message "Unsupported sharded checkpoint version" (t.version : int)];
  if not (Sexp.equal t.tree (tree layout))
  then raise_s [%message "Sharded checkpoint field names, global shapes or types differ"];
  let source = Mesh.create ~axes:t.axes ~devices:t.devices in
  let leaves = Layout.leaves layout in
  let expected = List.length leaves
  and actual = List.length t.leaves in
  if expected <> actual
  then
    raise_s
      [%message "Sharded checkpoint leaf count differs" (expected : int) (actual : int)];
  List.iter2_exn leaves t.leaves ~f:(fun (~path, ~layout) entry ->
    let original =
      Sharding.create
        ~padding:`Zero
        source
        ~global:(Sharding.global layout)
        ~axes:entry.split
    in
    if not (equal_leaf (leaf ~path original) entry)
    then raise_s [%message "Inconsistent sharded checkpoint slices" (path : string list)])
;;

type interval =
  { source : int
  ; destination : int
  ; length : int
  }

(* Enumerate contiguous row-major runs common to an unpadded source file and a local,
   possibly padded, tensor. Combine whole trailing dimensions, including the case in which
   one read fills the entire destination. All offsets and lengths here count elements. *)
let runs piece ~slice:({ offsets; lengths } : Sharding.slice) ~dims =
  let overlap =
    Iarray.mapi piece.offsets ~f:(fun i origin ->
      let start = Int.max origin offsets.:(i) in
      let stop = Int.min (origin + piece.lengths.:(i)) (offsets.:(i) + lengths.:(i)) in
      { source = start - origin
      ; destination = start - offsets.:(i)
      ; length = stop - start
      })
  in
  if Iarray.exists overlap ~f:(fun x -> x.length <= 0)
  then None
  else
    Some
      (fun ~f ->
        let rec suffix i ~stride =
          if i < 0
          then f ~source:0 ~destination:0 ~length:stride
          else (
            let length = overlap.:(i).length in
            if length = piece.lengths.:(i) && length = dims.:(i)
            then suffix (i - 1) ~stride:(stride * length)
            else prefix 0 ~source:0 ~destination:0 ~last:i ~stride)
        and prefix i ~source ~destination ~last ~stride =
          let interval = overlap.:(i) in
          let source = (source * piece.lengths.:(i)) + interval.source in
          let destination = (destination * dims.:(i)) + interval.destination in
          if i = last
          then
            f
              ~source:(source * stride)
              ~destination:(destination * stride)
              ~length:(interval.length * stride)
          else
            for j = 0 to interval.length - 1 do
              prefix
                (i + 1)
                ~source:(source + j)
                ~destination:(destination + j)
                ~last
                ~stride
            done
        in
        suffix (Iarray.length overlap - 1) ~stride:1)
;;
