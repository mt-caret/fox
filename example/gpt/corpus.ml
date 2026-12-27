open! Core
open! Ox
open! Fox_core

type t =
  { ids : int array
  ; split : int
  ; chars : char array
  ; encode : int Char.Map.t
  }

let of_string text =
  let split = String.length text * 9 / 10 in
  if split <= Model.context || String.length text - split <= Model.context
  then invalid_arg "Training and validation text each need at least 65 bytes";
  let chars =
    String.prefix text split
    |> String.fold ~init:Char.Set.empty ~f:Set.add
    |> Set.to_array
  in
  let encode =
    Array.mapi chars ~f:(fun i c -> c, i) |> Array.to_list |> Char.Map.of_alist_exn
  in
  let ids =
    Array.init (String.length text) ~f:(fun i ->
      match Map.find encode text.[i] with
      | Some id -> id
      | None ->
        invalid_arg
          (sprintf "Validation byte %C at offset %d is absent from training" text.[i] i))
  in
  { ids; split; chars; encode }
;;

let load ?data () =
  match data with
  | None -> Fox_datasets.Datasets.shakespeare () |> of_string
  | Some path -> In_channel.read_all path |> of_string
;;

let check_prompt_exn t prompt =
  if String.is_empty prompt then invalid_arg "-prompt cannot be empty when generating";
  String.iteri prompt ~f:(fun i c ->
    if not (Map.mem t.encode c)
    then invalid_arg (sprintf "-prompt byte %C at offset %d is absent from training" c i))
;;

let generation_input t text =
  let n = Int.min (Buffer.length text) Model.context in
  let start = Buffer.length text - n in
  let ids =
    Iarray.init Model.context ~f:(fun i ->
      if i < n then Map.find_exn t.encode (Buffer.nth text (start + i)) else 0)
    |> Tensor.indices
    |> Tensor.reshape ~dims:[: 1; Model.context :]
    |> Value.of_tensor
  in
  (* Right padding never contributes to the logits at the last real position. *)
  ~ids, ~position:(Value.of_i64 (I64.of_int (n - 1)))
;;

let batch_size = 8

let batch t ~start =
  let offsets = Iarray.init batch_size ~f:start in
  let width = Model.context + 1 in
  Tensor.Typed.I64.init_flat ~dims:[: batch_size; width :] ~f:(fun i ->
    I64.of_int t.ids.(offsets.:(i / width) + (i % width)))
  |> Value.of_typed_tensor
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
