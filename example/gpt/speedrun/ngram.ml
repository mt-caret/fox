open! Core
open! Ox
open! Fox_core

(* A fresh history per training window, including the first actual bigram. Row and sign
   multipliers follow modded-nanogpt at 6a5a4e7 (track_1_short/ngram_table.py). Store each
   pair of channels in adjacent even and odd slots. *)
let sign_rows = 8192
let padding = 256

module Layout = struct
  type t =
    { rows : Value.t [@shape [ capacity ]]
    ; slots : Value.t [@shape [ count; batch; time; 2 ]]
    ; codes : Value.t [@shape [ count; batch; time; 2 ]]
    }
  [@@deriving fox]

  let release t = tree_of_t t |> Value_tree.flatten |> List.iter ~f:Fox_jit.release
end

module Dictionary = struct
  type t =
    { rows_per_channel : int
    ; staging_rows : int option
    ; normal : int iarray
    }

  let create ~rows_per_channel ~staging_rows ~normal =
    Option.iter staging_rows ~f:(fun n ->
      if n <= 0 then invalid_arg "Expected a positive staging row count");
    if rows_per_channel < 2 || rows_per_channel > 1 lsl 28
    then invalid_arg "Expected between 2 and 268435456 n-gram rows per channel";
    let normal =
      match normal with
      | None -> Iarray.init 65_536 ~f:Fn.id
      | Some path ->
        let bytes = In_channel.read_all path in
        if String.length bytes <> 50304 * 2 then invalid_arg "Expected 50304 uint16 IDs";
        Iarray.init 50304 ~f:(fun i ->
          Char.to_int bytes.[i * 2] lor (Char.to_int bytes.[(i * 2) + 1] lsl 8))
    in
    { rows_per_channel; staging_rows; normal }
  ;;

  let prepare { rows_per_channel; staging_rows; normal } windows =
    let count, batch, time =
      match Tensor.dims windows with
      | [: count; batch; window :] when count > 0 && batch > 0 && window > 1 ->
        count, batch, window - 1
      | _ -> invalid_arg "Ngram.prepare expected nonempty [count; batch; window]"
    in
    let windows = Tensor.to_typed_exn Int64 windows |> Tensor.Typed.I64.to_iarray in
    let reserved = rows_per_channel - 1 in
    let dims = [: count; batch; time; 2 :] in
    let capacity = count * batch * time * 2 in
    let slots = Array.create ~len:capacity 0 in
    let codes = Array.create ~len:capacity 0 in
    let rows = Array.create ~len:capacity 0 in
    let used = ref 0 in
    (* This lookup maps row IDs to compact slots in order of first occurrence. Linear
       probing can always find space as at most half the buckets are used. Size the map by
       this batch, independent of the physical embedding table. *)
    let capacity_mask = Int.ceil_pow2 (2 * capacity) - 1 in
    let lookup = Array.create ~len:(capacity_mask + 1) (-1) in
    let rec intern row bucket =
      let slot = lookup.(bucket) in
      if slot < 0
      then (
        let slot = !used in
        incr used;
        rows.(slot) <- row;
        lookup.(bucket) <- slot;
        slot)
      else if rows.(slot) = row
      then slot
      else intern row ((bucket + 1) land capacity_mask)
    in
    let intern row = intern row (row land capacity_mask) in
    let reduce x = Int32.to_int_exn (Int32.of_int_trunc x) % reserved in
    let history row =
      let source = row * (time + 1) in
      let first = row * time * 2 in
      let prev = ref 0 in
      let older = ref 0 in
      for t = 0 to time - 1 do
        let x = I64.to_int_trunc windows.:(source + t) in
        let x = normal.:(x) in
        let store channel row hash =
          let slot = intern ((row * 2) + channel) in
          let i = first + (t * 2) + channel in
          slots.(i) <- slot;
          codes.(i) <- hash land (sign_rows - 1)
        in
        if t = 0
        then store 0 reserved 0
        else
          store
            0
            (reduce (x * 36_313 lxor (!prev * 27_191)))
            (x * 48_271 lxor (!prev * 30_011));
        if t < 2
        then store 1 reserved 0
        else
          store
            1
            (reduce (x * 17_351 lxor (!prev * 60_961) lxor (!older * 45_259)))
            (x * 58_699 lxor (!prev * 39_779) lxor (!older * 26_801));
        older := !prev;
        prev := x
      done
    in
    for row = 0 to (count * batch) - 1 do
      history row
    done;
    (* Keep at most two compiled sizes per batch shape. The slots still describe every
       token. Only the final row list can shed padding. *)
    let capacity =
      match staging_rows with
      | Some n when !used <= n -> Int.min n capacity
      | Some _ | None -> capacity
    in
    (* Spread padding over a few empty rows to avoid a hot atomic address. *)
    let rows =
      Tensor.Typed.I64.init_flat ~dims:[: capacity :] ~f:(fun i ->
        I64.of_int
          (if i < !used then rows.(i) else (2 * rows_per_channel) + (i land (padding - 1))))
    in
    let values data =
      Tensor.Typed.I64.init_flat ~dims ~f:(fun i -> I64.of_int data.(i))
      |> Value.of_typed_tensor
    in
    { Layout.rows = Value.of_typed_tensor rows
    ; slots = values slots
    ; codes = values codes
    }
  ;;
end

module Table = struct
  type t =
    { weights : Value.t [@shape [ rows; width ]]
    ; state : Value.t [@shape [ rows; 2 ]]
    }
  [@@deriving fox]

  let leaves t = tree_of_t t |> Value_tree.flatten
  let release t = List.iter (leaves t) ~f:Fox_jit.release
end

(* Compute a gather over two logical banks. The host is current through step k-1. At step
   k+1 a row that step k also touched must come from the device. Include the moment and
   timestamp even when the weight itself has not moved. *)
let%fox forward
  ~(indices : (Value.t[@shape [ rows ]]))
  ~(new_weights : (Value.t[@shape [ written; width ]]))
  ~(new_state : (Value.t[@shape [ written; 2 ]]))
  ({ weights; state } : Table.t)
  : Table.t
  =
  let pick ~staged ~latest =
    Value.gather (Value.concat [ staged; latest ] ~dim:0) ~dim:0 ~indices
  in
  { weights = pick ~staged:weights ~latest:new_weights
  ; state = pick ~staged:state ~latest:new_state
  }
;;

module Host_config = struct
  type t =
    { threads : int
    ; prefer_huge_pages : bool
    }

  let create ~threads ~prefer_huge_pages =
    if threads <= 0
    then raise_s [%message "Expected a positive host thread count" (threads : int)];
    { threads; prefer_huge_pages }
  ;;

  let default = create ~threads:1 ~prefer_huge_pages:true
end

(* A compact batch has one row per distinct hash, followed by padding. Preserve the table
   representation exactly. Both the gradient sum and the row optimizer still run on the
   same device as the decoder. *)
module Host_table = struct
  type rows = (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Genarray.t
  type weights = (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
  type state = (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Genarray.t

  type buffers =
    { weights : weights
    ; state : state
    }

  type forwarding =
    indices:Value.t -> new_weights:Value.t -> new_state:Value.t -> Table.t -> Table.t

  type latest =
    { ids : Value.t
    ; values : Table.t
    }

  type t =
    { table : buffers
    ; forward : forwarding
    ; mutable latest : latest option
    ; mutable scratch : buffers option
    }

  external read_rows
    :  rows
    -> table_weights:weights
    -> table_state:state
    -> batch_weights:weights
    -> batch_state:state
    -> unit
    = "fox_ngram_rows_read"

  external write_rows
    :  rows
    -> table_weights:weights
    -> table_state:state
    -> batch_weights:weights
    -> batch_state:state
    -> unit
    = "fox_ngram_rows_write"

  let allocate ~rows ~width =
    let open Bigarray in
    { weights = Genarray.create int16_unsigned c_layout [| rows; width |]
    ; state = Genarray.create float32 c_layout [| rows; 2 |]
    }
  ;;

  external prefer_huge_pages : weights -> unit = "fox_ngram_prefer_huge_pages"

  (* Large Bigarray fills release the runtime lock. Give each thread a disjoint interval
     of rows before any aliases escape. Join all started threads even if a later creation
     or the caller's own fill fails. *)
  let clear weights ~threads =
    let open Bigarray.Genarray in
    let rows = nth_dim weights 0 in
    let threads = Int.min threads rows in
    if threads <= 1
    then fill weights 0
    else (
      let block = rows / threads in
      let extra = rows % threads in
      let clear_part i =
        let start = (block * i) + Int.min i extra in
        let length = block + Bool.to_int (i < extra) in
        fill (sub_left weights start length) 0
      in
      let running = ref [] in
      let start i =
        let result = ref None in
        let run () = result := Some (Or_error.try_with (fun () -> clear_part i)) in
        let worker = Core_thread.create ~on_uncaught_exn:`Print_to_stderr run () in
        running := (worker, result) :: !running
      in
      Exn.protect
        ~finally:(fun () ->
          List.iter !running ~f:(fun (worker, _) -> Core_thread.join worker))
        ~f:(fun () ->
          for i = 0 to threads - 2 do
            start i
          done;
          clear_part (threads - 1));
      List.iter !running ~f:(fun (_, result) ->
        Or_error.ok_exn (Option.value_exn !result)))
  ;;

  let create ~client ~(config : Host_config.t) ~rows ~width =
    let t = allocate ~rows ~width in
    if config.prefer_huge_pages then prefer_huge_pages t.weights;
    clear t.weights ~threads:config.threads;
    Bigarray.Genarray.fill t.state 0.;
    let forward = Fox.jit ~client ~check_indices:false ~dispatch:`Async forward in
    { table = t; scratch = None; forward; latest = None }
  ;;

  (* No user code observes a view of this storage. The upload has captured it before
     returning and only the private host table can initiate another operation. *)
  let staging t ~count =
    let open Bigarray.Genarray in
    match t.scratch with
    | Some scratch when nth_dim scratch.weights 0 >= count ->
      { weights = sub_left scratch.weights 0 count
      ; state = sub_left scratch.state 0 count
      }
    | None | Some _ ->
      let batch = allocate ~rows:count ~width:(nth_dim t.table.weights 1) in
      t.scratch <- Some batch;
      batch
  ;;

  let indices rows =
    Value.to_typed_tensor_exn Int64 rows |> Tensor.Private.to_int64_bigarray
  ;;

  let read t ~rows : Table.t =
    let rows = indices rows in
    let batch = staging t ~count:(Bigarray.Genarray.nth_dim rows 0) in
    read_rows
      rows
      ~table_weights:t.table.weights
      ~table_state:t.table.state
      ~batch_weights:batch.weights
      ~batch_state:batch.state;
    { weights = Tensor.Private.of_bfloat16_bigarray batch.weights |> Value.of_typed_tensor
    ; state = Tensor.Private.of_float32_bigarray batch.state |> Value.of_typed_tensor
    }
  ;;

  let commit t ~rows ({ weights; state } : Table.t) =
    (* Download both arrays before changing the host table. A failed transfer may
       invalidate the staging area, but it cannot leave stale moments under new weights. *)
    let ids = indices rows in
    let batch = staging t ~count:(Bigarray.Genarray.nth_dim ids 0) in
    let dst = Tensor.Private.of_bfloat16_bigarray batch.weights |> Tensor.of_typed in
    Fox_jit.blit_to_tensor weights ~dst;
    let dst = Tensor.Private.of_float32_bigarray batch.state |> Tensor.of_typed in
    Fox_jit.blit_to_tensor state ~dst;
    write_rows
      ids
      ~table_weights:t.table.weights
      ~table_state:t.table.state
      ~batch_weights:batch.weights
      ~batch_state:batch.state
  ;;

  (* Allocate a map proportional to the compact batch. A collision in the map cannot
     change the chosen row. Inactive padding is allowed to repeat, so resolve ties the
     same way as the serial host commit (last slot wins). *)
  let addresses ~written ~requested =
    let ids v = Value.to_typed_tensor_exn Int64 v |> Tensor.Typed.I64.to_iarray in
    let written = ids written in
    let requested = ids requested in
    let rows = Iarray.length requested in
    let mask = Int.ceil_pow2 (2 * Iarray.length written) - 1 in
    let slots = Array.create ~len:(mask + 1) (-1) in
    let rec find id at =
      let j = slots.(at) in
      if j < 0 || I64.O.(written.:(j) = id) then at else find id ((at + 1) land mask)
    in
    let bucket id = find id (I64.to_int_trunc id land mask) in
    for i = 0 to Iarray.length written - 1 do
      slots.(bucket written.:(i)) <- i
    done;
    Tensor.Typed.I64.init_flat ~dims:[: rows :] ~f:(fun i ->
      let j = slots.(bucket requested.:(i)) in
      I64.of_int (if j < 0 then i else rows + j))
    |> Value.of_typed_tensor
  ;;

  let overlay t ~rows staged =
    match t.latest with
    | None -> staged
    | Some { ids; values = { weights; state } } ->
      Exn.protect
        ~finally:(fun () -> Table.release staged)
        ~f:(fun () ->
          let indices = addresses ~written:ids ~requested:rows in
          t.forward ~indices ~new_weights:weights ~new_state:state staged)
  ;;

  let drop t =
    Option.iter t.latest ~f:(fun { values; ids = _ } -> Table.release values);
    t.latest <- None
  ;;

  let drain t =
    Option.iter t.latest ~f:(fun { ids; values } ->
      commit t ~rows:ids values;
      drop t)
  ;;

  let accept t ~rows values =
    (* The current scan and sparse update have already been submitted. Let their
       computation overlap the download of the preceding update. If that download fails,
       keep the old result and release the new one. *)
    match drain t with
    | () -> t.latest <- Some { ids = rows; values }
    | exception exn ->
      Table.release values;
      raise exn
  ;;
end

type store =
  | Device of Table.t
  | Host of Host_table.t
  | Closed

let%fox initialize
  ~(rows : (int[@static]))
  ~(width : (int[@static]))
  (zero : (Value.t[@shape []]))
  : weights:(Value.t[@shape [ rows; width ]]) * state:(Value.t[@shape [ rows; 2 ]])
  =
  ( ~weights:(Value.broadcast (Value.cast zero Bfloat16) ~dims:[: rows; width :])
  , ~state:(Value.broadcast zero ~dims:[: rows; 2 :]) )
;;

let%fox signed
  ~(signs : (Value.t[@shape [ pool; width ]]))
  ~(codes : (Value.t[@shape [ count; batch; time; 2 ]]))
  (x : (Value.t[@shape [ count; batch; time; 2; width ]]))
  : (Value.t[@shape [ count; batch; time; 2; width ]])
  =
  Value.mul x (Value.gather signs ~dim:0 ~indices:codes)
;;

(* Resolve compact slot IDs to physical rows before reading the table. Keep only the
   signed sum across the decoder scan. The lookup needs neither the moment nor the
   timestamp of any row. *)
let%fox pull
  ~(compact : (bool[@static]))
  ~(signs : (Value.t[@shape [ pool; width ]]))
  ~(weights : (Value.t[@shape [ n; width ]]))
  ({ rows; slots; codes } : Layout.t)
  : (Value.t[@shape [ count; batch; time; width ]])
  =
  let physical = if compact then slots else Value.gather rows ~dim:0 ~indices:slots in
  Value.gather weights ~dim:0 ~indices:physical
  |> (signed [@fox]) ~signs ~codes
  |> Value.sum ~dims:(`Just [ 3 ])
;;

module Schedule = struct
  type t =
    { step : Value.t [@shape []]
    ; learning_rate : Value.t [@shape []]
    ; correction : Value.t [@shape []]
    }
  [@@deriving fox]

  let create ~step ~peak ~rate =
    { step = Value.of_float ~type_:Float32 (Float.of_int step)
    ; learning_rate = Value.of_float ~type_:Float32 (peak *. rate)
    ; correction =
        Value.of_float ~type_:Float32 (Float.sqrt (1. -. (0.95 ** Float.of_int step)))
    }
  ;;
end

(* Each row has one second moment and the last step at which it was active. No first
   moment or unguarded weight decay can change a sleeping row. *)
let%fox update
  ~(gradients : (Value.t[@shape [ rows; width ]]))
  ({ weights; state } : Table.t)
  ({ step; learning_rate; correction } : Schedule.t)
  : Table.t
  =
  let expand x ~like = Value.broadcast x ~dims:(Value.dims like) in
  let column start = Value.slice state ~dim:1 ~start ~stop:(start + 1) in
  let previous = column 0 in
  let last = column 1 in
  let now = expand step ~like:last in
  let elapsed = Value.sub now last in
  let discount = Value.scale elapsed (Float.log 0.95) |> Value.exp in
  let mean =
    Value.mul gradients gradients |> Value.mean ~dims:(`Just [ 1 ]) ~keep_dims:true
  in
  let squares = Value.add (Value.mul previous discount) (Value.scale mean 0.05) in
  let positive x = Value.gt x (expand (Value.scalar_like x 0.) ~like:x) in
  let denom =
    Value.add
      (Value.sqrt squares)
      (expand (Value.scalar_like squares 1e-10) ~like:squares)
  in
  let scale =
    Value.div (expand (Value.mul learning_rate correction) ~like:squares) denom
  in
  let step = Value.mul gradients (expand scale ~like:gradients) in
  let weights = Value.cast weights Float32 in
  let decay = Value.scale (Value.mul learning_rate learning_rate) 0.025 in
  let decay = Value.mul weights (expand decay ~like:weights) in
  let decay =
    Value.select
      ~mask:(positive (Value.mul gradients weights))
      ~on_true:decay
      ~on_false:(expand (Value.scalar_like weights 0.) ~like:weights)
  in
  let weights =
    Value.sub weights (Value.add step decay) |> fun x -> Value.cast x Bfloat16
  in
  let state =
    let state' = Value.concat [ squares; now ] ~dim:1 in
    Value.select
      ~mask:(expand (positive mean) ~like:state)
      ~on_true:state'
      ~on_false:state
  in
  { weights; state }
;;

let%fox replace
  ~(indices : (Value.t[@shape [ n ]]))
  ~(previous : (Value.t[@shape [ n; width ]]))
  ~(next : (Value.t[@shape [ n; width ]]))
  (base : (Value.t[@shape [ rows; width ]]))
  : (Value.t[@shape [ rows; width ]])
  =
  (* Every real destination occurs exactly once. Padding is always zero. Clear the old
     values first to avoid rounding a BF16 difference twice. *)
  Value.index_add base ~dim:0 ~indices ~updates:(Value.neg previous)
  |> Value.index_add ~dim:0 ~indices ~updates:next
;;

let%fox push
  ~(compact : (bool[@static]))
  ~(signs : (Value.t[@shape [ pool; width ]]))
  ~(schedule : Schedule.t)
  ~(gradient : (Value.t[@shape [ count; batch; time; width ]]))
  ({ rows; slots; codes } : Layout.t)
  ({ weights; state } : Table.t)
  : Table.t
  =
  let capacity = (Value.dims rows).:(0) in
  let dims = Value.dims slots in
  let width = (Value.dims weights).:(1) in
  let gradients =
    Value.reshape gradient ~dims:(Iarray.append (Iarray.set dims 3 1) [: width :])
    |> Value.broadcast ~dims:(Iarray.append dims [: width :])
    |> (signed [@fox]) ~signs ~codes
    |> fun x ->
    Value.cast x Float32 |> Value.scatter_add ~dim:0 ~indices:slots ~size:capacity
  in
  (* [with_rows] retains exclusive use of the table across the forward and backward
     passes. These are still the weights that supplied the input embedding. *)
  let take x = if compact then x else Value.gather x ~dim:0 ~indices:rows in
  let current : Table.t = { weights = take weights; state = take state } in
  let next = (update [@fox]) ~gradients current schedule in
  if compact
  then next
  else (
    let assign = (replace [@fox]) ~indices:rows in
    { weights = assign ~previous:current.weights ~next:next.weights weights
    ; state = assign ~previous:current.state ~next:next.state state
    })
;;

module Lookup = struct
  type t =
    { source : Layout.t
    ; device : Layout.t
    ; snapshot : Table.t option
    ; embedding : Value.t
    }

  let release { source = _; device; snapshot; embedding } =
    Option.iter snapshot ~f:Table.release;
    Layout.release device;
    Fox_jit.release embedding
  ;;

  let create ~client ~store ~load source =
    let uploaded = ref [] in
    let upload x =
      let device = Fox_jit.device_put ~client x in
      uploaded := device :: !uploaded;
      device
    in
    match
      let device =
        Layout.tree_of_t source |> Value_tree.map ~f:upload |> Layout.t_of_tree
      in
      let ~snapshot, ~weights =
        match store with
        | Device t -> ~snapshot:None, ~weights:t.weights
        | Host t ->
          let owned = !uploaded in
          let batch =
            Host_table.read t ~rows:source.rows
            |> Table.tree_of_t
            |> Value_tree.map ~f:upload
            |> Table.t_of_tree
          in
          (* From here [overlay] owns both inputs. Track its two outputs instead. *)
          uploaded := owned;
          let batch = Host_table.overlay t ~rows:source.rows batch in
          uploaded := List.rev_append (Table.leaves batch) owned;
          ~snapshot:(Some batch), ~weights:batch.weights
        | Closed -> assert false
      in
      { source; device; snapshot; embedding = load ~weights device }
    with
    | t -> t
    | exception exn ->
      List.iter !uploaded ~f:Fox_jit.release;
      raise exn
  ;;
end

type status =
  | Idle
  | Running
  | Released

type t =
  { client : Openxla.Client.t
  ; dictionary : Dictionary.t
  ; mutable store : store
  ; mutable status : status
  ; mutable pending : Lookup.t option
  ; mutable last_step : int
  ; signs : Value.t
  ; peak : float
  ; load : weights:Value.t -> Layout.t -> Value.t
  ; write : schedule:Schedule.t -> gradient:Value.t -> Layout.t -> Table.t -> Table.t
  }

let create
  ~client
  ~host
  ~staging_rows
  ~rows_per_channel
  ~normal
  ~model_width
  ~width
  ~seed
  ~peak
  =
  if not Float.(is_finite peak && peak > 0.)
  then invalid_arg "Expected positive learning rate";
  let dictionary = Dictionary.create ~rows_per_channel ~staging_rows ~normal in
  let rows = (rows_per_channel * 2) + padding in
  if width <= 0 || width > Int.max_value / Int.max rows sign_rows
  then invalid_arg "Invalid n-gram row width";
  let store =
    match host with
    | Some config -> Host (Host_table.create ~client ~config ~rows ~width)
    | None ->
      let ~weights, ~state =
        Fox.jit ~client (initialize ~rows ~width) (Value.of_float32 0.s)
      in
      Device { Table.weights; state }
  in
  let signs =
    (* Preserve the common coordinates of each sign vector when narrowing the table.
       Streams 1 through 6 initialize the model and copy head, and 8 the projection. *)
    let stride = Int.max model_width width in
    let samples =
      Fox_random.fold_in (Fox_random.key seed) 7
      |> Fox_random.normal ~type_:Float32 ~dims:[: sign_rows; stride :]
      |> Value.to_typed_tensor_exn Float32
      |> Tensor.Typed.F32.to_iarray
    in
    Tensor.Typed.F32.init_rows ~rows:sign_rows ~columns:width ~f:(fun ~row ~column ->
      let x = samples.:((row * stride) + column) in
      if F32.O.(x < #0.s) then F32.unbox (-1.s) else #1.s)
    |> Value.of_typed_tensor
    |> Fox.jit
         ~client
         (let%fox convert (x : (Value.t[@shape [ n; d ]])) : (Value.t[@shape [ n; d ]]) =
            Value.cast x Bfloat16
          in
          convert)
  in
  let compact = Option.is_some host in
  let load =
    Fox.jit ~client ~check_indices:false ~dispatch:`Async (pull ~compact) ~signs
  in
  let write =
    Fox.jit
      ~client
      ~check_indices:false
      ~pack_scalars:true
      ~dispatch:`Async
      ~donate:(fun (~signs:_, ~schedule:_, ~gradient:_, _, table) -> Table.leaves table)
      (push ~compact)
      ~signs
  in
  { client
  ; dictionary
  ; store
  ; status = Idle
  ; pending = None
  ; last_step = 0
  ; signs
  ; peak
  ; load
  ; write
  }
;;

type prepared =
  { owner : t
  ; layout : Layout.t
  }

let prepare t windows = { owner = t; layout = Dictionary.prepare t.dictionary windows }

let check_idle t =
  match t.status with
  | Idle -> ()
  | Running -> invalid_arg "A sparse batch is already using this n-gram table"
  | Released -> invalid_arg "This n-gram table has been released"
;;

let take_pending t =
  let pending = t.pending in
  t.pending <- None;
  pending
;;

(* The layout belongs to its dictionary. Reuse a queued lookup only for this exact
   prepared batch. Every update takes or discards the lookup before writing new rows. *)
let lookup { owner; layout } =
  match take_pending owner with
  | Some pending when phys_equal pending.source layout -> pending
  | previous ->
    Option.iter previous ~f:Lookup.release;
    Lookup.create ~client:owner.client ~store:owner.store ~load:owner.load layout
;;

let with_table owner ~f =
  check_idle owner;
  owner.status <- Running;
  Exn.protect ~finally:(fun () -> owner.status <- Idle) ~f
;;

let prefetch batch =
  let t = batch.owner in
  with_table t ~f:(fun () -> t.pending <- Some (lookup batch))
;;

let with_rows batch ~f =
  with_table batch.owner ~f:(fun () ->
    let rows = lookup batch in
    Exn.protect
      ~finally:(fun () -> Lookup.release rows)
      ~f:(fun () ->
        f ~layout:rows.device ~snapshot:rows.snapshot ~embedding:rows.embedding))
;;

let with_embedding batch ~f =
  with_rows batch ~f:(fun ~layout:_ ~snapshot:_ ~embedding -> f embedding)
;;

let update_table batch ~step ~rate ~f =
  let t = batch.owner in
  if step <= t.last_step || step > 1 lsl 24
  then invalid_arg "Expected an increasing positive step representable in Float32";
  if not (Float.(rate >= 0.) && Float32.is_finite (Float32.of_float (t.peak *. rate)))
  then invalid_arg "Expected a finite nonnegative n-gram learning rate";
  let schedule = Schedule.create ~step ~peak:t.peak ~rate in
  with_rows batch ~f:(fun ~layout ~snapshot ~embedding ->
    let gradient = f embedding in
    Exn.protect
      ~finally:(fun () -> Fox_jit.release gradient)
      ~f:(fun () ->
        let apply table = t.write ~schedule ~gradient layout table in
        (match t.store, snapshot with
         | Device table, None -> t.store <- Device (apply table)
         | Host table, Some current ->
           Host_table.accept table ~rows:batch.layout.rows (apply current)
         | _ -> assert false);
        t.last_step <- step))
;;

let wait t =
  with_table t ~f:(fun () ->
    match t.store with
    | Device table -> List.iter (Table.leaves table) ~f:Fox_jit.block_until_ready
    | Host table -> Host_table.drain table
    | Closed -> assert false)
;;

let release t =
  check_idle t;
  t.status <- Released;
  Option.iter (take_pending t) ~f:Lookup.release;
  (match t.store with
   | Device table -> Table.release table
   | Host table -> Host_table.drop table
   | Closed -> ());
  t.store <- Closed;
  Fox_jit.release t.signs
;;

let%expect_test "staging rows keep all lookups when a batch barely fits or overflows" =
  let open Expect_test_helpers_core in
  let windows =
    Tensor.of_list2_exn Int64 [ [ 1L; 2L; 3L; 4L ] ] |> Tensor.reshape ~dims:[: 1; 1; 4 :]
  in
  let show staging_rows =
    let dictionary =
      Dictionary.create
        ~rows_per_channel:19
        ~staging_rows:(Some staging_rows)
        ~normal:None
    in
    let { Layout.rows; slots; codes } = Dictionary.prepare dictionary windows in
    let flat x = Value.to_tensor_exn x |> Tensor.reshape ~dims:[: 6 :] in
    print_s
      [%message
        (staging_rows : int)
          ~rows:(Value.to_tensor_exn rows : Tensor.t)
          ~slots:(flat slots : Tensor.t)
          ~codes:(flat codes : Tensor.t)]
  in
  show 4;
  [%expect
    {|
    ((staging_rows 4)
     (rows (36 37 14 9))
     (slots (0 1 2 1 2 3))
     (codes (0 0 3109 0 8155 4502)))
    |}];
  show 3;
  [%expect
    {|
    ((staging_rows 3)
     (rows (36 37 14 9 42 43))
     (slots (0 1 2 1 2 3))
     (codes (0 0 3109 0 8155 4502)))
    |}];
  show 7;
  [%expect
    {|
    ((staging_rows 7)
     (rows (36 37 14 9 42 43))
     (slots (0 1 2 1 2 3))
     (codes (0 0 3109 0 8155 4502)))
    |}];
  require_does_raise (fun () -> show 0);
  [%expect {| (Invalid_argument "Expected a positive staging row count") |}]
;;

let%expect_test "a row's final label and the next row cannot alter its hash" =
  let dictionary =
    Dictionary.create ~rows_per_channel:19 ~staging_rows:None ~normal:None
  in
  let show labels =
    let windows =
      Tensor.of_list2_exn Int64 labels |> Tensor.reshape ~dims:[: 1; 2; 4 :]
    in
    let { Layout.rows; slots; codes } = Dictionary.prepare dictionary windows in
    let ids =
      eval ~f:(fun () -> Value.gather rows ~dim:0 ~indices:slots) |> Value.to_tensor_exn
    in
    print_s [%message (ids : Tensor.t) ~signs:(Value.to_tensor_exn codes : Tensor.t)]
  in
  show [ [ 1L; 2L; 3L; 4L ]; [ 1L; 2L; 3L; 5L ] ];
  [%expect
    {|
    ((ids ((((36 37) (14 37) (14 9)) ((36 37) (14 37) (14 9)))))
     (signs ((((0 0) (3109 0) (8155 4502)) ((0 0) (3109 0) (8155 4502))))))
    |}];
  show [ [ 1L; 2L; 3L; 8L ]; [ 40L; 49_999L; 45_671L; 0L ] ];
  [%expect
    {|
    ((ids ((((36 37) (14 37) (14 9)) ((36 37) (34 37) (12 17)))))
     (signs ((((0 0) (3109 0) (8155 4502)) ((0 0) (3097 0) (5564 8))))))
    |}]
;;

let%expect_test "two signed lookups collide, a different row sleeps, and padding stays \
                 zero"
  =
  let f32 rows = Tensor.of_list2_exn Float32 rows |> Value.of_tensor in
  let bf16 rows = eval ~f:(fun () -> Value.cast (f32 rows) Bfloat16) in
  let table : Table.t =
    { weights = bf16 [ [ 1.s; -1.s ]; [ 0.s; 0.s ]; [ 2.s; 3.s ]; [ 0.s; 0.s ] ]
    ; state = f32 [ [ 2.s; 1.s ]; [ 0.s; 0.s ]; [ 5.s; 2.s ]; [ 0.s; 0.s ] ]
    }
  in
  let ids data =
    Tensor.indices data |> Tensor.reshape ~dims:[: 1; 1; 2; 2 :] |> Value.of_tensor
  in
  (* The compact slot and its table row must differ in this test. *)
  let layout : Layout.t =
    { rows = Value.indices [: 1; 0; 3; 3 :]
    ; slots = ids [: 1; 0; 1; 0 :]
    ; codes = ids [: 0; 0; 1; 0 :]
    }
  in
  let signs = bf16 [ [ 1.s; 1.s ]; [ -1.s; 1.s ] ] in
  let gradient =
    let a = bf16 [ [ 1.s; 1.s ]; [ 1.s; 3.s ] ] in
    eval ~f:(fun () -> Value.reshape a ~dims:[: 1; 1; 2; 2 :])
  in
  let embedding =
    Fox.jit ~result:`Host (pull ~compact:false) ~signs ~weights:table.weights layout
  in
  print_s [%sexp (Value.to_tensor_exn embedding : Tensor.t)];
  [%expect {| ((((1 -1) (-1 -1)))) |}];
  let schedule = Schedule.create ~step:5 ~peak:0.1 ~rate:1. in
  let { Table.weights; state } =
    Fox.jit ~result:`Host (push ~compact:false) ~signs ~schedule ~gradient layout table
  in
  print_s
    [%message
      ""
        ~weights:(Value.to_tensor_exn weights : Tensor.t)
        ~state:(Value.to_tensor_exn state : Tensor.t)];
  [%expect
    {|
    ((weights ((1 -1.1328125) (-0.134765625 -0.26953125) (2 3) (0 0)))
     (state ((2.02901244 5) (0.5 5) (5 2) (0 0))))
    |}]
;;

let%expect_test "a failed callback releases its embedding before another sparse update" =
  let open Expect_test_helpers_core in
  let table =
    create
      ~client:(Openxla.Client.cpus ~count:1)
      ~host:None
      ~staging_rows:None
      ~rows_per_channel:19
      ~normal:None
      ~model_width:2
      ~width:2
      ~seed:0
      ~peak:0.1
  in
  let windows =
    Tensor.of_list Int64 [ 1L; 2L; 3L ] |> Tensor.reshape ~dims:[: 1; 1; 3 :]
  in
  let batch = prepare table windows in
  let show () =
    with_embedding batch ~f:(fun x -> print_s [%sexp (Value.to_tensor_exn x : Tensor.t)])
  in
  prefetch batch;
  let previous = (Option.value_exn table.pending).embedding in
  with_embedding batch ~f:(fun x ->
    print_s [%sexp { reused = (phys_equal previous x : bool) }]);
  [%expect {| ((reused true)) |}];
  show ();
  [%expect {|
    (((
      (0 0)
      (0 0))))
    |}];
  require_does_raise (fun () ->
    update_table batch ~step:1 ~rate:1. ~f:(fun _ -> with_embedding batch ~f:Fn.id));
  [%expect {| (Invalid_argument "A sparse batch is already using this n-gram table") |}];
  (* Intervening writes must retire this speculative read. *)
  prefetch batch;
  let other = prepare table windows in
  update_table other ~step:1 ~rate:1. ~f:(fun _ ->
    Tensor.of_list Bfloat16 (List.map [ 1.; 1.; 0.; 0. ] ~f:Bfloat16.of_float)
    |> Tensor.reshape ~dims:[: 1; 1; 2; 2 :]
    |> Value.of_tensor);
  show ();
  [%expect
    {|
    (((
      (-0.200195312 -0.200195312)
      (-0.100097656 -0.100097656))))
    |}];
  let reject ~step ~rate =
    require_does_raise (fun () ->
      update_table batch ~step ~rate ~f:(fun _ ->
        failwith "Invalid schedule reached callback"))
  in
  reject ~step:1 ~rate:1.;
  [%expect
    {|
    (Invalid_argument
     "Expected an increasing positive step representable in Float32")
    |}];
  reject ~step:2 ~rate:Float.nan;
  [%expect {| (Invalid_argument "Expected a finite nonnegative n-gram learning rate") |}];
  prefetch batch;
  release table;
  require_does_raise show;
  [%expect {| (Invalid_argument "This n-gram table has been released") |}]
;;

let%expect_test "forward the latest copy across differently sized batches, collisions \
                 and padding"
  =
  let show ~written ~requested =
    let result =
      Host_table.addresses
        ~written:(Value.indices written)
        ~requested:(Value.indices requested)
      |> Value.to_tensor_exn
    in
    print_s [%sexp (result : Tensor.t)]
  in
  show ~written:[: 1; 9; 17; 1 :] ~requested:[: 1; 9; 2; 17; 18 :];
  [%expect {| (8 6 2 7 4) |}];
  show ~written:[: 44 :] ~requested:[: 44; 44; 12 :];
  [%expect {| (3 3 2) |}]
;;

let%expect_test "a zero-rate update forwards the moment to a larger batch after a gap" =
  let open Expect_test_helpers_core in
  let table =
    create
      ~client:(Openxla.Client.cpus ~count:1)
      ~host:(Some Host_config.default)
      ~staging_rows:None
      ~rows_per_channel:3
      ~normal:None
      ~model_width:1
      ~width:1
      ~seed:0
      ~peak:0.1
  in
  (* Each single-token microbatch uses just the two reserved rows. *)
  let batch count =
    Tensor.Typed.create Int64 ~dims:[: count; 1; 2 :] 1L
    |> Tensor.of_typed
    |> prepare table
  in
  let apply input ~step ~rate =
    update_table input ~step ~rate ~f:(fun embedding ->
      Tensor.Typed.create Bfloat16 ~dims:(Value.dims embedding) (Bfloat16.of_float 1.)
      |> Value.of_typed_tensor)
  in
  let host =
    match table.store with
    | Host t -> t
    | Device _ | Closed -> assert false
  in
  let committed () =
    let { Table.weights; state } = Host_table.read host ~rows:(Value.indices [: 4 :]) in
    let fields = Value.to_typed_tensor_exn Float32 state |> Tensor.Typed.F32.to_iarray in
    let field i =
      F32.box fields.:(i) |> Float32.to_float |> Float.round_decimal ~decimal_digits:6
    in
    print_s
      [%message
        ""
          ~weight:(Value.to_tensor_exn weights : Tensor.t)
          ~moment:(field 0 : float)
          ~last:(field 1 : float)]
  in
  let small = batch 1 in
  apply small ~step:1 ~rate:0.;
  require_does_raise (fun () ->
    update_table small ~step:5 ~rate:1. ~f:(fun _ -> failwith "No gradient"));
  [%expect {| (Failure "No gradient") |}];
  let large = batch 2 in
  prefetch large;
  wait table;
  committed ();
  [%expect {|
    ((weight ((0)))
     (moment 0.05)
     (last   1))
    |}];
  apply large ~step:5 ~rate:1.;
  wait table;
  committed ();
  [%expect
    {|
    ((weight ((0.194335938)))
     (moment 0.240725)
     (last   5))
    |}];
  require_does_raise (fun () -> with_embedding small ~f:(fun _ -> wait table));
  [%expect {| (Invalid_argument "A sparse batch is already using this n-gram table") |}];
  apply small ~step:6 ~rate:1.;
  let pending = (Option.value_exn host.latest).values in
  release table;
  require_does_raise (fun () -> Fox_jit.block_until_ready pending.weights);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}];
  require_does_raise (fun () -> Fox_jit.block_until_ready pending.state);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}]
;;

let%expect_test "parallel initialization clears exactly the selected rows" =
  let test ~rows ~width ~threads =
    let open Bigarray in
    let weights = Genarray.create int16_unsigned c_layout [| rows + 2; width |] in
    Genarray.fill weights 17;
    Host_table.clear (Genarray.sub_left weights 1 rows) ~threads;
    let errors ~first ~last ~expected =
      let count = ref 0 in
      for i = first to last do
        for j = 0 to width - 1 do
          if Genarray.get weights [| i; j |] <> expected then Int.incr count
        done
      done;
      !count
    in
    let before = errors ~first:0 ~last:0 ~expected:17 in
    let uncleared = errors ~first:1 ~last:rows ~expected:0 in
    let after = errors ~first:(rows + 1) ~last:(rows + 1) ~expected:17 in
    print_s [%message (before : int) (uncleared : int) (after : int)]
  in
  test ~rows:13 ~width:1025 ~threads:3;
  [%expect {| ((before 0) (uncleared 0) (after 0)) |}];
  test ~rows:2 ~width:7 ~threads:8;
  [%expect {| ((before 0) (uncleared 0) (after 0)) |}]
;;

let%expect_test "reject an invalid count and propagate a failed thread creation" =
  let open Expect_test_helpers_core in
  require_does_raise (fun () -> Host_config.create ~threads:0 ~prefer_huge_pages:false);
  [%expect {| ("Expected a positive host thread count" (threads 0)) |}];
  let fail = Core_thread.For_testing.create_should_raise in
  let weights = Bigarray.(Genarray.create int16_unsigned c_layout [| 2; 3 |]) in
  let saved = Atomic.exchange fail true in
  Exn.protect
    ~finally:(fun () -> Atomic.set fail saved)
    ~f:(fun () -> require_does_raise (fun () -> Host_table.clear weights ~threads:2));
  [%expect {| "Core_thread.create requested to raise" |}]
;;

let%expect_test "a bad index or failed second transfer preserves both host arrays" =
  let open Expect_test_helpers_core in
  let client = Openxla.Client.cpus ~count:1 in
  let table = Host_table.create ~client ~config:Host_config.default ~rows:3 ~width:2 in
  let device tensor = Value.of_typed_tensor tensor |> Fox_jit.device_put ~client in
  let values : Table.t =
    { weights =
        Tensor.Typed.create Bfloat16 ~dims:[: 2; 2 :] (Bfloat16.of_float 4.) |> device
    ; state = Tensor.Typed.create Float32 ~dims:[: 2; 2 :] 7.s |> device
    }
  in
  require_does_raise (fun () ->
    Host_table.commit table ~rows:(Value.indices [: 1; 3 :]) values);
  [%expect {| (Invalid_argument "Ngram: row outside the host table") |}];
  Fox_jit.release values.state;
  require_does_raise (fun () ->
    Host_table.commit table ~rows:(Value.indices [: 1; 2 :]) values);
  [%expect {| (Invalid_argument "Fox: device value has been released") |}];
  Table.release values;
  let { Table.weights; state } =
    Host_table.read table ~rows:(Value.indices [: 0; 1; 2 :])
  in
  print_s
    [%message
      ""
        ~weights:(Value.to_tensor_exn weights : Tensor.t)
        ~state:(Value.to_tensor_exn state : Tensor.t)];
  [%expect
    {|
    ((weights (
       (0 0)
       (0 0)
       (0 0)))
     (state (
       (0 0)
       (0 0)
       (0 0))))
    |}]
;;
