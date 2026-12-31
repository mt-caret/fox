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
    ; normal : int iarray
    }

  let create ~rows_per_channel ~normal =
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
    { rows_per_channel; normal }
  ;;

  let prepare { rows_per_channel; normal } windows =
    let count, batch, time =
      match Tensor.dims windows with
      | [: count; batch; window :] when window > 1 -> count, batch, window - 1
      | _ -> invalid_arg "Ngram.prepare expected [count; batch; window]"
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
    (* Padding avoids recompilation as the number of unique rows changes. Spread padding
       over a few empty rows to avoid a hot atomic address. *)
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

module Cache = struct
  type t =
    { weights : Value.t [@shape [ capacity; width ]]
    ; state : Value.t [@shape [ capacity; 2 ]]
    }
  [@@deriving fox]

  let leaves t = tree_of_t t |> Value_tree.flatten
  let release t = List.iter (leaves t) ~f:Fox_jit.release
end

module Pull = struct
  type t =
    { cache : Cache.t
    ; embedding : Value.t [@shape [ count; batch; time; width ]]
    }
  [@@deriving fox]
end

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

let%fox pull
  ~(signs : (Value.t[@shape [ pool; width ]]))
  ({ weights; state } : Table.t)
  ({ rows; slots; codes } : Layout.t)
  : Pull.t
  =
  let take x = Value.gather x ~dim:0 ~indices:rows in
  let cache : Cache.t = { weights = take weights; state = take state } in
  let embedding =
    Value.gather cache.weights ~dim:0 ~indices:slots
    |> (signed [@fox]) ~signs ~codes
    |> Value.sum ~dims:(`Just [ 3 ])
  in
  { cache; embedding }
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
  ~(gradients : (Value.t[@shape [ capacity; width ]]))
  ({ weights; state } : Cache.t)
  ({ step; learning_rate; correction } : Schedule.t)
  : Cache.t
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
  ~(signs : (Value.t[@shape [ pool; width ]]))
  ~(schedule : Schedule.t)
  ~(cache : Cache.t)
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
  let next = (update [@fox]) ~gradients cache schedule in
  let assign = (replace [@fox]) ~indices:rows in
  { weights = assign ~previous:cache.weights ~next:next.weights weights
  ; state = assign ~previous:cache.state ~next:next.state state
  }
;;

module Lookup = struct
  type t =
    { source : Layout.t
    ; device : Layout.t
    ; result : Pull.t
    }

  let release { source = _; device; result = { cache; embedding } } =
    Layout.release device;
    Cache.release cache;
    Fox_jit.release embedding
  ;;

  let create ~client ~load source =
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
      { source; device; result = load device }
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
  ; mutable table : Table.t
  ; mutable status : status
  ; mutable pending : Lookup.t option
  ; mutable last_step : int
  ; signs : Value.t
  ; peak : float
  ; load : Table.t -> Layout.t -> Pull.t
  ; write :
      schedule:Schedule.t
      -> cache:Cache.t
      -> gradient:Value.t
      -> Layout.t
      -> Table.t
      -> Table.t
  }

let create ~client ~rows_per_channel ~normal ~model_width ~width ~seed ~peak =
  if not Float.(is_finite peak && peak > 0.)
  then invalid_arg "Expected positive learning rate";
  let dictionary = Dictionary.create ~rows_per_channel ~normal in
  let rows = (rows_per_channel * 2) + padding in
  if width <= 0 || width > Int.max_value / Int.max rows sign_rows
  then invalid_arg "Invalid n-gram row width";
  let ~weights, ~state =
    Fox.jit ~client (initialize ~rows ~width) (Value.of_float32 0.s)
  in
  let table = { Table.weights; state } in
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
  let load = Fox.jit ~client ~check_indices:false ~dispatch:`Async pull ~signs in
  let write =
    Fox.jit
      ~client
      ~check_indices:false
      ~pack_scalars:true
      ~dispatch:`Async
      ~donate:(fun (~signs:_, ~schedule:_, ~cache:_, ~gradient:_, _, table) ->
        Table.leaves table)
      push
      ~signs
  in
  { client
  ; dictionary
  ; table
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
    Lookup.create ~client:owner.client ~load:(owner.load owner.table) layout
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
    let { Pull.cache; embedding } = rows.result in
    Exn.protect
      ~finally:(fun () -> Lookup.release rows)
      ~f:(fun () -> f ~layout:rows.device ~cache ~embedding))
;;

let with_embedding batch ~f =
  with_rows batch ~f:(fun ~layout:_ ~cache:_ ~embedding -> f embedding)
;;

let update_table batch ~step ~rate ~f =
  let t = batch.owner in
  if step <= t.last_step || step > 1 lsl 24
  then invalid_arg "Expected an increasing positive step representable in Float32";
  if not (Float.(rate >= 0.) && Float32.is_finite (Float32.of_float (t.peak *. rate)))
  then invalid_arg "Expected a finite nonnegative n-gram learning rate";
  let schedule = Schedule.create ~step ~peak:t.peak ~rate in
  with_rows batch ~f:(fun ~layout ~cache ~embedding ->
    let gradient = f embedding in
    Exn.protect
      ~finally:(fun () -> Fox_jit.release gradient)
      ~f:(fun () ->
        t.table <- t.write ~schedule ~cache ~gradient layout t.table;
        t.last_step <- step))
;;

let wait t = List.iter (Table.leaves t.table) ~f:Fox_jit.block_until_ready

let release t =
  check_idle t;
  t.status <- Released;
  Option.iter (take_pending t) ~f:Lookup.release;
  Table.release t.table;
  Fox_jit.release t.signs
;;

let%expect_test "a row's final label and the next row cannot alter its hash" =
  let dictionary = Dictionary.create ~rows_per_channel:19 ~normal:None in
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
  let layout : Layout.t =
    { rows = Value.indices [: 0; 1; 3; 3 :]
    ; slots = ids [: 0; 1; 0; 1 :]
    ; codes = ids [: 0; 0; 1; 0 :]
    }
  in
  let signs = bf16 [ [ 1.s; 1.s ]; [ -1.s; 1.s ] ] in
  let gradient =
    let a = bf16 [ [ 1.s; 1.s ]; [ 1.s; 3.s ] ] in
    eval ~f:(fun () -> Value.reshape a ~dims:[: 1; 1; 2; 2 :])
  in
  let { Pull.cache; embedding } = Fox.jit ~result:`Host pull ~signs table layout in
  print_s [%sexp (Value.to_tensor_exn embedding : Tensor.t)];
  [%expect {| ((((1 -1) (-1 -1)))) |}];
  let schedule = Schedule.create ~step:5 ~peak:0.1 ~rate:1. in
  let { Table.weights; state } =
    Fox.jit ~result:`Host push ~signs ~schedule ~cache ~gradient layout table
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

let%expect_test "a failed callback releases its cache before another sparse update" =
  let open Expect_test_helpers_core in
  let table =
    create
      ~client:(Openxla.Client.cpus ~count:1)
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
  let previous = (Option.value_exn table.pending).result.embedding in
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
