open! Core
open! Ox_kernel
open! Fox_core

type format =
  | Uint16_le
  | Fineweb

let check_size ~file ~bytes =
  if bytes = 0 || bytes % 2 <> 0
  then
    raise_s
      [%message "Expected a nonempty uint16 token file" (file : string) (bytes : int)]
;;

let payload_exn ~format ~file data =
  let bytes = Bigstring.length data in
  check_size ~file ~bytes;
  let has_header =
    bytes >= 1024
    && Bigstring.get_int32_le data ~pos:0 = 20_240_520
    && Bigstring.get_int32_le data ~pos:4 = 1
    && Bigstring.get_int32_le data ~pos:8 = (bytes - 1024) / 2
  in
  match format with
  | Uint16_le ->
    if has_header then raise_s [%message "Unexpected FineWeb header" (file : string)];
    data
  | Fineweb ->
    if (not has_header) || bytes = 1024
    then raise_s [%message "Invalid FineWeb shard header" (file : string) (bytes : int)];
    Bigstring.sub_shared data ~pos:1024
;;

let map_file_exn ~format path =
  Core_unix.with_file path ~mode:[ O_RDONLY ] ~f:(fun fd ->
    let file = Filename.basename path in
    let bytes = (Core_unix.fstat fd).st_size |> Int64.to_int_exn in
    check_size ~file ~bytes;
    payload_exn ~format ~file (Bigstring_unix.map_file ~shared:false fd bytes))
;;

let map_file ~format path =
  Or_error.try_with (fun () -> map_file_exn ~format path)
  |> Or_error.tag_s ~tag:[%message "Fox_data.map_file" (path : string)]
;;

type shard =
  { data : Bigstring.t
  ; start : int
  ; stop : int
  }

type split =
  [ `Train
  | `Validation
  ]
[@@deriving sexp_of]

type order =
  | Sequential
  | Random of { seed : int }

type t =
  { shards : shard iarray
  ; tokens : int
  ; vocabulary : int
  ; split : split
  ; order : order
  ; batch_size : int
  ; local_size : int
  ; first_row : int
  ; context : int
  }

let create_exn
  ?(replicas = 1)
  ?(replica = 0)
  ?(vocabulary = 65_536)
  ~batch_size
  ~context
  ~order
  ~split
  payloads
  =
  let tokens = ref 0 in
  let shards =
    Iarray.mapi payloads ~f:(fun index data ->
      let bytes = Bigstring.length data in
      if bytes = 0 || bytes % 2 <> 0
      then raise_s [%message "Invalid uint16 payload" (index : int) (bytes : int)];
      let start = !tokens in
      if bytes / 2 > Int.max_value - start then invalid_arg "Token count overflow";
      tokens := start + (bytes / 2);
      { data; start; stop = !tokens })
  in
  let tokens = !tokens in
  if batch_size <= 0 || context <= 0 || context >= tokens
  then
    raise_s
      [%message
        "Invalid token batch"
          (batch_size : int)
          (context : int)
          (split : split)
          ~available_tokens:(tokens : int)];
  if replicas <= 0 || replica < 0 || replica >= replicas || batch_size % replicas <> 0
  then
    raise_s
      [%message
        "Expected equal nonempty replica slices"
          (batch_size : int)
          (replicas : int)
          (replica : int)];
  if vocabulary < 1 || vocabulary > 65_536
  then raise_s [%message "Invalid uint16 vocabulary" (vocabulary : int)];
  let local_size = batch_size / replicas in
  if local_size > Int.max_value / 8 / (context + 1)
  then invalid_arg "Local batch size in bytes overflows";
  { shards
  ; tokens
  ; vocabulary
  ; split
  ; order
  ; batch_size
  ; local_size
  ; first_row = replica * local_size
  ; context
  }
;;

let steps t =
  match t.order with
  | Sequential -> Some ((t.tokens - 1) / t.context / t.batch_size)
  | Random _ -> None
;;

let batch_bytes t = 8 * t.local_size * (t.context + 1)

let random_draw t ~seed ~step =
  let rng = Splittable_random.of_int seed in
  let rng =
    match t.split with
    | `Train -> rng
    | `Validation -> Splittable_random.split rng
  in
  Splittable_random.perturb rng step;
  (* Advance the same global sampler on each replica without reading other rows. *)
  let draw () = Splittable_random.int rng ~lo:0 ~hi:(t.tokens - t.context - 1) in
  for _ = 1 to t.first_row do
    ignore (draw () : int)
  done;
  draw
;;

let row_starts t ~step ~count =
  match t.order with
  | Sequential ->
    fun ~row ->
      let global_step = step + (row / t.local_size) in
      let within = t.first_row + (row % t.local_size) in
      ((global_step * t.batch_size) + within) * t.context
  | Random { seed } ->
    let draws = Iarray.init count ~f:(fun i -> random_draw t ~seed ~step:(step + i)) in
    fun ~row -> draws.:(row / t.local_size) ()
;;

let locate shards pos =
  let rec search lo hi =
    if lo = hi
    then lo
    else (
      let mid = lo + ((hi - lo) / 2) in
      if pos < shards.:(mid).stop then search lo mid else search (mid + 1) hi)
  in
  search 0 (Iarray.length shards - 1)
;;

type batch =
  { step : int
  ; next_step : int
  ; windows : Value.t
  }

let read_exn ?(count = 1) t ~step =
  if step < 0
     || count < 1
     || step > Int.max_value - count
     || count > Int.max_value / batch_bytes t
  then raise_s [%message "Invalid batch range" (step : int) (count : int)];
  Option.iter (steps t) ~f:(fun available ->
    if step > available - count
    then
      raise_s
        [%message
          "Sequential batch outside the stream"
            ~split:(t.split : split)
            (step : int)
            (count : int)
            (available : int)]);
  let draw = row_starts t ~step ~count in
  let windows =
    Tensor.Typed.I64.init_rows
      ~rows:(count * t.local_size)
      ~columns:(t.context + 1)
      ~f:(fun ~row ->
        let start = draw ~row in
        (* Columns are filled in order. A row may cross any number of payloads. *)
        let index = ref (locate t.shards start) in
        fun ~column ->
          let pos = start + column in
          if pos = t.shards.:(!index).stop then Int.incr index;
          let shard = t.shards.:(!index) in
          let id = Bigstring.get_uint16_le shard.data ~pos:(2 * (pos - shard.start)) in
          if id >= t.vocabulary
          then
            raise_s
              [%message
                "Token outside vocabulary"
                  ~split:(t.split : split)
                  (pos : int)
                  (id : int)
                  ~vocabulary:(t.vocabulary : int)];
          I64.of_int id)
    |> Value.of_typed_tensor
  in
  { step; next_step = step + count; windows }
;;

let read ?count t ~step =
  Or_error.try_with (fun () -> read_exn ?count t ~step)
  |> Or_error.tag_s ~tag:[%message "Fox_data.read" (step : int)]
;;
