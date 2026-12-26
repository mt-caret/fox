open! Core
open! Fox_core

type t =
  { ids : int array
  ; split : int
  ; chars : char array
  ; encode : int Char.Map.t
  }

let load () =
  let text = Fox_datasets.Datasets.shakespeare () in
  let split = String.length text * 9 / 10 in
  let chars =
    String.prefix text split
    |> String.fold ~init:Char.Set.empty ~f:Set.add
    |> Set.to_array
  in
  let encode =
    Array.mapi chars ~f:(fun i c -> c, i) |> Array.to_list |> Char.Map.of_alist_exn
  in
  let ids = Array.init (String.length text) ~f:(fun i -> Map.find_exn encode text.[i]) in
  { ids; split; chars; encode }
;;

let batch_size = 8

let batch t ~start =
  let offsets = Iarray.init batch_size ~f:start in
  let get shift =
    Tensor.Typed.I64.init ~dims:[: batch_size; Model.context :] ~f:(fun i ->
      Ox_kernel.I64.of_int t.ids.(offsets.:(i.:(0)) + i.:(1) + shift))
    |> Value.of_typed_tensor
  in
  get 0, get 1
;;

let train t ~step ~seed =
  let rng = Splittable_random.of_int seed in
  Splittable_random.perturb rng step;
  batch t ~start:(fun _ ->
    Splittable_random.int rng ~lo:0 ~hi:(t.split - Model.context - 1))
;;

let validation t ~batch_index =
  let len = Array.length t.ids - t.split - Model.context in
  batch t ~start:(fun i -> t.split + (((batch_index * batch_size) + i) * len / 64))
;;
