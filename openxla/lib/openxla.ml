open! Base
open! Ox_kernel
open Bigarray

exception Error of string

let () = Stdlib.Callback.Safe.register_exception "ocaml_openxla.error" (Error "")

module Backend = struct
  let load = Raw.load
end

module Element_type = struct
  type t =
    | F32
    | F64
    | S32
    | S64
    | Pred
    | S8
    | U8
    | S16
    | U16
    | F16
    | BF16
  [@@deriving equal]

  let to_string = function
    | F32 -> "f32"
    | F64 -> "f64"
    | S32 -> "s32"
    | S64 -> "s64"
    | Pred -> "pred"
    | S8 -> "s8"
    | U8 -> "u8"
    | S16 -> "s16"
    | U16 -> "u16"
    | F16 -> "f16"
    | BF16 -> "bf16"
  ;;

  let float_accumulator = function
    | F16 | BF16 | F32 -> Some F32
    | F64 -> Some F64
    | Pred | S8 | U8 | S16 | U16 | S32 | S64 -> None
  ;;

  let width = function
    | Pred | S8 | U8 -> 1
    | S16 | U16 | F16 | BF16 -> 2
    | F32 | S32 -> 4
    | F64 | S64 -> 8
  ;;

  let to_int = function
    | F32 -> 0
    | F64 -> 1
    | S32 -> 2
    | S64 -> 3
    | Pred -> 4
    | S8 -> 5
    | U8 -> 6
    | S16 -> 7
    | U16 -> 8
    | F16 -> 9
    | BF16 -> 10
  ;;

  let of_int = function
    | 0 -> F32
    | 1 -> F64
    | 2 -> S32
    | 3 -> S64
    | 4 -> Pred
    | 5 -> S8
    | 6 -> U8
    | 7 -> S16
    | 8 -> U16
    | 9 -> F16
    | 10 -> BF16
    | _ -> raise (Error "Unsupported element type returned by backend")
  ;;

  let of_kind kind = of_int (Raw.element_type kind)
end

let[@zero_alloc] check_rank rank =
  if rank > 16 then invalid_arg "Openxla: maximum rank is 16"
;;

let snapshot dims =
  check_rank (Array.length dims);
  Iarray.of_array dims
;;

let[@zero_alloc] check_dims element_type (dims @ local) =
  let rank = Iarray.length dims in
  check_rank rank;
  (* An empty tensor has size zero even if a prefix of the product overflows. *)
  let empty = ref false in
  for i = 0 to rank - 1 do
    let n = Iarray.get dims i in
    if n < 0 then invalid_arg "Openxla: negative dimension";
    if n = 0 then empty := true
  done;
  if !empty
  then 0
  else (
    let elements = ref 1 in
    for i = 0 to rank - 1 do
      let n = Iarray.get dims i in
      if !elements > Int.max_value / n
      then invalid_arg "Openxla: tensor dimensions overflow";
      elements := !elements * n
    done;
    if !elements > Int.max_value / Element_type.width element_type
    then invalid_arg "Openxla: tensor byte size overflows";
    !elements)
;;

module Shape = struct
  type t =
    { element_type : Element_type.t
    ; dims : int iarray
    ; elements : int
    }
  [@@deriving equal]

  let create_iarray element_type dims =
    { element_type; dims; elements = check_dims element_type dims }
  ;;

  let create element_type dims = create_iarray element_type (snapshot dims)
  let element_type t = t.element_type
  let dims t = Iarray.to_array t.dims
  let dims_iarray t = t.dims
  let dim t axis = Iarray.get t.dims axis
  let rank t = Iarray.length t.dims
  let num_elements t = t.elements

  let to_string t =
    let dims =
      Iarray.to_list t.dims |> List.map ~f:Int.to_string |> String.concat ~sep:","
    in
    String.concat [ Element_type.to_string t.element_type; "["; dims; "]" ]
  ;;

  let of_raw (dtype, dims) = create_iarray (Element_type.of_int dtype) dims
end

module Client = struct
  type t = Raw.client

  let cpu () = Raw.client 0

  let cpus ~count =
    if count < 1 then invalid_arg "Openxla: expected at least one CPU device";
    Raw.client count
  ;;

  let create_gpus
    ?plugin
    ?(memory_fraction = 0.75)
    ?(preallocate = false)
    ~(devices @ local)
    ~distributed
    ()
    =
    let path =
      match plugin with
      | Some "" -> invalid_arg "Openxla: empty GPU plugin path"
      | Some path -> path
      | None -> Option.value (Sys.getenv "OPENXLA_GPU_PLUGIN") ~default:""
    in
    if not Float.(memory_fraction > 0. && memory_fraction <= 1.)
    then invalid_arg "Openxla: GPU memory fraction must be in (0, 1]";
    Raw.gpu path devices memory_fraction preallocate ~distributed
  ;;

  let gpus ?plugin ?memory_fraction ?preallocate ~(devices @ local) () =
    create_gpus ?plugin ?memory_fraction ?preallocate ~devices ~distributed:None ()
  ;;

  let check_address address =
    let invalid () =
      invalid_arg "Openxla: expected a coordinator address of the form host:port"
    in
    match String.rsplit2 address ~on:':' with
    | Some (host, port)
      when (not (String.is_empty host))
           && (not
                 (String.exists host ~f:(fun c ->
                    Char.is_whitespace c || Char.equal c '\000' || Char.equal c '/')))
           && String.for_all port ~f:Char.is_digit ->
      (match Int.of_string_opt port with
       | Some n when n > 0 && n <= 65535 -> ()
       | _ -> invalid ())
    | _ -> invalid ()
  ;;

  let distributed_gpus
    ?plugin
    ?memory_fraction
    ?preallocate
    ?(timeout_seconds = 120)
    ~(devices @ local)
    ~coordinator_address
    ~process_id
    ~num_processes
    ()
    =
    check_address coordinator_address;
    let max_int32 = Int32.to_int_exn Int32.max_value in
    if num_processes < 1 || num_processes > max_int32
    then invalid_arg "Openxla: expected a positive 32-bit process count";
    if process_id < 0 || process_id >= num_processes
    then invalid_arg "Openxla: process_id must be in [0, num_processes)";
    if timeout_seconds < 1 || timeout_seconds > max_int32
    then invalid_arg "Openxla: expected a positive 32-bit timeout in seconds";
    let distributed =
      Some { Raw.coordinator_address; process_id; num_processes; timeout_seconds }
    in
    create_gpus ?plugin ?memory_fraction ?preallocate ~devices ~distributed ()
  ;;

  let distributed_gpus_from_env
    ?plugin
    ?memory_fraction
    ?preallocate
    ?timeout_seconds
    ?(devices @ local)
    ()
    =
    let read name =
      match Sys.getenv name with
      | Some value -> value
      | None -> invalid_arg ("Openxla: missing " ^ name)
    in
    let read_int name =
      match Int.of_string_opt (read name) with
      | Some n -> n
      | None -> invalid_arg ("Openxla: expected an integer in " ^ name)
    in
    let devices =
      match Sys.getenv "OPENXLA_LOCAL_DEVICE_COUNT", devices with
      | None, Some ids -> ids
      | None, None -> [: 0 :]
      | Some _, _ ->
        let count = read_int "OPENXLA_LOCAL_DEVICE_COUNT" in
        let visible = read "CUDA_VISIBLE_DEVICES" in
        if String.is_empty visible
           || count <> 1 + String.count visible ~f:(Char.equal ',')
        then invalid_arg "Openxla: CUDA_VISIBLE_DEVICES does not match the launcher";
        (match devices with
         | None -> Iarray.init count ~f:Fn.id
         | Some ids ->
           if Iarray.length ids <> count
              || Iarray.Local.existsi ids ~f:(fun local ordinal -> local <> ordinal)
           then invalid_arg "Openxla: list all launcher GPUs in local order starting at 0";
           ids)
    in
    distributed_gpus
      ?plugin
      ?memory_fraction
      ?preallocate
      ?timeout_seconds
      ~devices
      ~coordinator_address:(read "OPENXLA_COORDINATOR_ADDRESS")
      ~process_id:(read_int "OPENXLA_PROCESS_ID")
      ~num_processes:(read_int "OPENXLA_NUM_PROCESSES")
      ()
  ;;

  let shutdown = Raw.shutdown

  let gpu ?plugin ?(device = 0) ?memory_fraction ?preallocate () =
    gpus ?plugin ?memory_fraction ?preallocate ~devices:[: device :] ()
  ;;

  let plugin ~name ~path () =
    if String.is_empty name then invalid_arg "Openxla: empty PJRT plugin name";
    if String.is_empty path then invalid_arg "Openxla: empty PJRT plugin path";
    Raw.plugin ~name ~path
  ;;

  let metal ?plugin:plugin_path ?name () =
    let path =
      match plugin_path with
      | Some "" -> invalid_arg "Openxla: empty Metal plugin path"
      | Some path -> path
      | None ->
        (match Sys.getenv "OPENXLA_METAL_PLUGIN" with
         | Some path when not (String.is_empty path) -> path
         | _ ->
           invalid_arg
             "Openxla: pass ~plugin or set OPENXLA_METAL_PLUGIN to a Metal PJRT plugin")
    in
    let name =
      match name with
      | Some name -> name
      | None ->
        let base =
          match String.rsplit2 path ~on:'/' with
          | Some (_, base) -> base
          | None -> path
        in
        if String.is_substring (String.lowercase base) ~substring:"mps"
        then "mps"
        else "mtl"
    in
    plugin ~name ~path ()
  ;;

  let platform_name client = fst (Raw.client_info client)
  let device_kind client = snd (Raw.client_info client)

  module Cuda_capability = struct
    type t =
      { major : int
      ; minor : int
      }
    [@@deriving sexp_of]
  end

  let cuda_capability client =
    let open Option.Let_syntax in
    let%bind major, minor = String.lsplit2 (Raw.cuda_capability client) ~on:'.' in
    let%bind major = Int.of_string_opt major in
    let%bind minor = Int.of_string_opt minor in
    if major <= 0 || minor < 0 then None else Some { Cuda_capability.major; minor }
  ;;

  let device_count client = Raw.device_count client ~local_only:false
  let local_device_count client = Raw.device_count client ~local_only:true
  let process_index = Raw.process_index

  let bytes_in_use client =
    let bytes = Raw.bytes_in_use client in
    if Int64.(bytes < 0L) then None else Some bytes
  ;;
end

module Buffer = struct
  type t = Raw.buffer

  let of_bigarray ?(device = 0) client (array @ local) : t @ unique =
    { Raw.handle = Raw.buffer client ~device array false }
  ;;

  let of_bf16_bits ?(device = 0) client (array @ local) : t @ unique =
    { Raw.handle = Raw.buffer client ~device array true }
  ;;

  let device = Raw.buffer_device
  let await_ready = Raw.buffer_await_ready
  let shape (t @ local) = Shape.of_raw (Raw.buffer_shape t)
  let blit_to_bigarray (t @ local) ~(dst @ local) = Raw.buffer_copy t dst false
  let blit_to_bf16_bits (t @ local) ~(dst @ local) = Raw.buffer_copy t dst true

  let copy (t @ local) kind ~bf16_bits =
    let s = shape t in
    let expected =
      match bf16_bits with
      | true -> Element_type.BF16
      | false -> Element_type.of_kind kind
    in
    if not (Element_type.equal expected (Shape.element_type s))
    then invalid_arg "Openxla.Buffer.to_bigarray: kind does not match buffer element type";
    let array = Genarray.create kind c_layout (Shape.dims s) in
    Raw.buffer_copy t array bf16_bits;
    array
  ;;

  let to_bigarray (t @ local) ~kind = copy t kind ~bf16_bits:false
  let to_bf16_bits (t @ local) = copy t int16_unsigned ~bf16_bits:true
  let retain (t @ local) : t @ unique = { Raw.handle = Raw.buffer_retain t }
  let release (t @ local unique) = Raw.buffer_release t
  let reference_count = Raw.buffer_reference_count

  let donated_parameter (t @ local) =
    let index = Raw.buffer_donated_parameter t in
    if index < 0 then None else Some index
  ;;

  let with_release (t @ local unique) (f : (t @ local -> 'a) @ local once) =
    match f (borrow_ t) with
    | result ->
      release t;
      result
    | exception exn ->
      let bt = Backtrace.Exn.most_recent () in
      release t;
      Exn.raise_with_original_backtrace exn bt
  ;;

  (* The native slots are heap objects. Give the caller only local borrows of them, and
     hold the roots until cleanup on either return path. *)
  type scope = { mutable owned : t list }

  let with_scope_unique (f : (scope @ local -> 'a @ unique) @ local once) : 'a @ unique =
    let scope = stack_ { owned = [] } in
    match f scope with
    | result ->
      List.iter scope.owned ~f:Raw.buffer_release;
      result
    | exception exn ->
      let bt = Backtrace.Exn.most_recent () in
      List.iter scope.owned ~f:Raw.buffer_release;
      Exn.raise_with_original_backtrace exn bt
  ;;

  let with_scope (f : (scope @ local -> 'a) @ local once) =
    let { Modes.Aliased.aliased } =
      with_scope_unique (fun scope -> { Modes.Aliased.aliased = f scope })
    in
    aliased
  ;;

  let register (scope @ local) t =
    scope.owned <- t :: scope.owned;
    t
  ;;

  let of_bigarray_in ?device (scope @ local) client (array @ local) =
    register scope (of_bigarray ?device client array)
  ;;

  let of_bf16_bits_in ?device (scope @ local) client (array @ local) =
    register scope (of_bf16_bits ?device client array)
  ;;

  let retain_in (scope @ local) (t @ local) = register scope (retain t)
end

module Replica_groups = struct
  type t =
    { members : int iarray iarray
    ; ranks : int iarray
    }

  let members t = t.members
  let group_size t = Iarray.length t.members.:(0)
  let replicas t = Iarray.length t.ranks

  let create members =
    let count = Iarray.length members in
    if count = 0 then invalid_arg "Openxla.Replica_groups: expected at least one group";
    let size = Iarray.length members.:(0) in
    if size = 0 then invalid_arg "Openxla.Replica_groups: groups must be nonempty";
    if size > 0x7fff_ffff / count
    then invalid_arg "Openxla.Replica_groups: too many replicas";
    if Iarray.exists members ~f:(fun row -> Iarray.length row <> size)
    then invalid_arg "Openxla.Replica_groups: groups must have equal sizes";
    let replicas = size * count in
    let ranks = Array.create ~len:replicas (-1) in
    Iarray.iter members ~f:(fun row ->
      Iarray.iteri row ~f:(fun rank replica ->
        if replica < 0 || replica >= replicas
        then invalid_arg "Openxla.Replica_groups: replica out of range";
        if ranks.(replica) <> -1
        then invalid_arg "Openxla.Replica_groups: duplicate replica";
        ranks.(replica) <- rank));
    { members; ranks = Iarray.of_array ranks }
  ;;

  let rank t ~replica =
    if replica < 0 || replica >= replicas t
    then invalid_arg "Openxla.Replica_groups: replica out of range";
    t.ranks.:(replica)
  ;;

  let global_targets t ~(targets @ local) =
    let size = group_size t in
    if Iarray.length targets <> size
    then invalid_arg "Openxla.Op.collective_permute: expected one target per group member";
    let global = Array.create ~len:(replicas t) None in
    Iarray.iter t.members ~f:(fun row ->
      Iarray.iteri row ~f:(fun rank source ->
        match targets.:(rank) with
        | None -> ()
        | Some target ->
          if target < 0 || target >= size
          then invalid_arg "Openxla.Op.collective_permute: group target out of range";
          global.(source) <- Some row.:(target))
      [@nontail]);
    Iarray.of_array global
  ;;
end

module Builder = struct
  type t = Raw.builder

  let create name =
    if String.contains name '\000' then invalid_arg "Openxla: builder name contains NUL";
    Raw.builder name
  ;;
end

module Op = struct
  type t = Raw.op

  let parameter builder ~index ?(name = "") shape =
    if index < 0 then invalid_arg "Openxla: negative parameter index";
    if String.contains name '\000' then invalid_arg "Openxla: parameter name contains NUL";
    Raw.parameter
      builder
      (Element_type.to_int (Shape.element_type shape))
      (Shape.dims_iarray shape)
      index
      name
  ;;

  let constant builder (array @ local) = Raw.constant builder array false
  let constant_bf16_bits builder (array @ local) = Raw.constant builder array true
  let scalar_f32 = Raw.scalar_f32
  let scalar_f64 = Raw.scalar_f64
  let scalar_s32 = Raw.scalar_s32
  let scalar_s64 = Raw.scalar_s64
  let scalar_pred = Raw.scalar_pred
  let shape (op @ local) = Shape.of_raw (Raw.op_shape op)
  let add = Raw.binary 0
  let sub = Raw.binary 1
  let mul = Raw.binary 2
  let div = Raw.binary 3
  let min = Raw.binary 4
  let max = Raw.binary 5
  let eq = Raw.binary 6
  let ne = Raw.binary 7
  let lt = Raw.binary 8
  let le = Raw.binary 9
  let gt = Raw.binary 10
  let ge = Raw.binary 11
  let bit_and = Raw.binary 12
  let bit_or = Raw.binary 13
  let bit_xor = Raw.binary 14
  let pow = Raw.binary 15
  let select ~mask ~on_true ~on_false = Raw.select mask on_true on_false
  let neg = Raw.unary 0
  let exp = Raw.unary 1
  let log = Raw.unary 2
  let tanh = Raw.unary 3
  let sqrt = Raw.unary 4
  let abs = Raw.unary 5
  let sin = Raw.unary 6
  let cos = Raw.unary 7
  let bit_not = Raw.unary 8
  let expm1 = Raw.unary 9
  let log1p = Raw.unary 10
  let rsqrt = Raw.unary 11
  let erf = Raw.unary 12
  let zeros_like = Raw.unary 13
  let ones_like = Raw.unary 14
  let round_f4e2m1fn = Raw.unary 16
  let round_f8e4m3fn = Raw.unary 17
  let round_f8e5m2 = Raw.unary 18
  let decode_f8e4m3fn = Raw.unary 19
  let nvfp4_dot = Raw.nvfp4_dot
  let packed_nvfp4_dot = Raw.packed_nvfp4_dot

  (* MLIR dictionary strings escape bytes with two hexadecimal digits. In particular,
     OCaml's decimal escapes would corrupt multi-line TTIR. *)
  let quote_mlir text =
    let out = Stdlib.Buffer.create (String.length text) in
    Stdlib.Buffer.add_char out '"';
    String.iter text ~f:(function
      | ' ' .. '~' as c when not (Char.equal c '"' || Char.equal c '\\') ->
        Stdlib.Buffer.add_char out c
      | c -> Stdlib.Buffer.add_string out (Printf.sprintf "\\%02X" (Char.to_int c)));
    Stdlib.Buffer.add_char out '"';
    Stdlib.Buffer.contents out
  ;;

  type alias = Raw.alias =
    { parameter : int
    ; output : int
    }

  let unsafe_triton_call
    ?(aliases @ local = [::])
    ~name
    ~ir
    ~grid:(~x, ~y, ~z)
    ~num_warps
    ~num_stages
    ~results
    (operands @ local)
    =
    if String.is_empty name
       || (not
             (String.for_all name ~f:(function
               | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
               | _ -> false)))
       || Char.is_digit name.[0]
    then invalid_arg "Openxla.Op.unsafe_triton_call: invalid kernel identifier";
    if String.is_empty ir || String.contains ir '\000'
    then invalid_arg "Openxla.Op.unsafe_triton_call: invalid kernel source";
    if x < 1 || x > 0x7fff_ffff || y < 1 || y > 65535 || z < 1 || z > 65535
    then invalid_arg "Openxla.Op.unsafe_triton_call: invalid CUDA grid";
    (match num_warps with
     | 1 | 2 | 4 | 8 | 16 | 32 -> ()
     | _ -> invalid_arg "Openxla.Op.unsafe_triton_call: invalid warp count");
    if num_stages < 1 || num_stages > 0x7fff_ffff
    then invalid_arg "Openxla.Op.unsafe_triton_call: invalid pipeline stage count";
    let config =
      Printf.sprintf
        "{debug = false, global_scratch_memory_size = 0 : i32, grid_x = %d : i32, grid_y \
         = %d : i32, grid_z = %d : i32, ir = %s, is_tma_allowed = false, name = %s, \
         num_stages = %d : i32, num_warps = %d : i32}"
        x
        y
        z
        (quote_mlir ir)
        (quote_mlir name)
        num_stages
        num_warps
    in
    let outputs =
      Iarray.map results ~f:(fun shape ->
        Element_type.to_int (Shape.element_type shape), Shape.dims_iarray shape)
    in
    Raw.triton_call config operands outputs aliases
  ;;

  let optimization_barrier = Raw.unary 15
  let replica_id = Raw.replica_id
  let optimization_barrier_many = Raw.optimization_barrier_many

  module Cudnn_attention = struct
    type op = t
    type dropout = rate:float * seed:op

    type t =
      { qkv : op
      ; dropout : dropout option
      ; window : int
      ; output : op
      ; stats : op
      }

    let window_size = function
      | None -> 0
      | Some w ->
        if w <= 0 then invalid_arg "Openxla: attention window must be positive";
        w
    ;;

    let forward ?window ?dropout qkv =
      let window = window_size window in
      let results =
        match dropout with
        | None -> Raw.cudnn_attention ~window ~backward:false ~rate:0. (stack_ [: qkv :])
        | Some (~rate, ~seed) ->
          if not Float.(rate > 0. && rate < 1.)
          then invalid_arg "Openxla: dropout rate must be strictly between zero and one";
          Raw.cudnn_attention ~window ~backward:false ~rate (stack_ [: qkv; seed :])
      in
      { qkv; dropout; window; output = results.:(0); stats = results.:(1) }
    ;;

    let output t = t.output

    let backward { qkv; dropout; window; output; stats } ~cotangent =
      let results =
        match dropout with
        | None ->
          Raw.cudnn_attention
            ~window
            ~backward:true
            ~rate:0.
            (stack_ [: qkv; stats; cotangent; output :])
        | Some (~rate, ~seed) ->
          Raw.cudnn_attention
            ~window
            ~backward:true
            ~rate
            (stack_ [: qkv; stats; cotangent; output; seed :])
      in
      results.:(0)
    ;;

    module Segments = struct
      type t =
        { starts : op
        ; slots_per_row : int
        ; lengths : op
        ; offsets : op
        ; overflow : op
        }

      let create ~slots_per_row starts =
        if slots_per_row < 2
        then invalid_arg "Openxla: segmented attention needs at least two slots per row";
        let result =
          Raw.separate_attention ~window:0 ~slots_per_row (stack_ [: starts :])
        in
        { starts
        ; slots_per_row
        ; lengths = result.:(0)
        ; offsets = result.:(1)
        ; overflow = result.:(2)
        }
      ;;

      let lengths t = t.lengths
      let offsets t = t.offsets
      let overflow t = t.overflow
    end

    module Separate = struct
      type t =
        { query : op
        ; key : op
        ; value : op
        ; segments : Segments.t option
        ; window : int
        ; output : op
        ; stats : op
        }

      let forward ?segments ?window ~query ~key ~value () =
        let window = window_size window in
        let results =
          match (segments : Segments.t option) with
          | None ->
            Raw.separate_attention
              ~window
              ~slots_per_row:0
              (stack_ [: query; key; value :])
          | Some layout ->
            Raw.separate_attention
              ~window
              ~slots_per_row:layout.slots_per_row
              (stack_ [: query; key; value; layout.starts :])
        in
        { query
        ; key
        ; value
        ; segments
        ; window
        ; output = results.:(0)
        ; stats = results.:(1)
        }
      ;;

      let output t = t.output

      let backward { query; key; value; segments; window; output; stats } ~cotangent =
        let gradients =
          match segments with
          | None ->
            Raw.separate_attention
              ~window
              ~slots_per_row:0
              (stack_ [: query; key; value; stats; cotangent; output :])
          | Some layout ->
            Raw.separate_attention
              ~window
              ~slots_per_row:layout.slots_per_row
              (stack_ [: query; key; value; stats; cotangent; output; layout.starts :])
        in
        ~query:gradients.:(0), ~key:gradients.:(1), ~value:gradients.:(2)
      ;;
    end
  end

  let sigmoid x =
    if Option.is_none (Element_type.float_accumulator (Shape.element_type (shape x)))
    then invalid_arg "Openxla.Op.sigmoid: expected floating-point input";
    let one = ones_like x in
    let z = exp (neg (abs x)) in
    select ~mask:(ge x (zeros_like x)) ~on_true:one ~on_false:z
    |> fun numerator -> div numerator (add one z)
  ;;

  let slice_iarray ?(strides @ local) op ~(starts @ local) ~(limits @ local) =
    let input = shape op in
    let rank = Shape.rank input in
    let strides =
      match strides with
      | Some s -> s
      | None -> Iarray.init rank ~f:(fun _ -> 1)
    in
    if Iarray.length starts <> rank
       || Iarray.length limits <> rank
       || Iarray.length strides <> rank
    then invalid_arg "Openxla.Op.slice: expected one start, limit and stride per axis";
    for i = 0 to rank - 1 do
      let start = Iarray.get starts i
      and limit = Iarray.get limits i in
      if start < 0 || start > limit || limit > Shape.dim input i
      then invalid_arg "Openxla.Op.slice: expected 0 <= start <= limit <= dimension size";
      if Iarray.get strides i <= 0
      then invalid_arg "Openxla.Op.slice: strides must be positive"
    done;
    Raw.slice op starts limits strides
  ;;

  let slice ?strides op ~starts ~limits =
    slice_iarray
      ?strides:(Option.map strides ~f:snapshot)
      op
      ~starts:(snapshot starts)
      ~limits:(snapshot limits)
  ;;

  let normalize_axis input axis =
    let rank = Shape.rank input in
    let axis = if axis < 0 then axis + rank else axis in
    if axis < 0 || axis >= rank then invalid_arg "Openxla.Op: axis out of range";
    axis
  ;;

  let group_size groups ~replicas =
    if replicas < 1 || replicas > 0x7fff_ffff
    then invalid_arg "Openxla.Op: expected a positive 32-bit replica count";
    match groups with
    | None -> replicas
    | Some groups ->
      if replicas <> Replica_groups.replicas groups
      then invalid_arg "Openxla.Op: replica groups do not match the global replica count";
      Replica_groups.group_size groups
  ;;

  let collective ?(concat_axis = 0) operation operand ~groups ~axis ~replicas =
    let members =
      match groups with
      | None -> [::]
      | Some groups -> Replica_groups.members groups
    in
    Raw.collective operation operand ~axis ~concat_axis ~replicas ~members
  ;;

  let replica_rank builder ~groups =
    collective
      Raw.Replica_rank
      (replica_id builder)
      ~groups:(Some groups)
      ~axis:0
      ~replicas:(Replica_groups.replicas groups)
  ;;

  let all_reduce_sum ?groups operand =
    let replicas = Option.value_map groups ~default:0 ~f:Replica_groups.replicas in
    collective Raw.All_reduce_sum operand ~groups ~axis:0 ~replicas
  ;;

  let all_gather ?groups operand ~axis ~replicas =
    let size = group_size groups ~replicas in
    let input = shape operand in
    let axis = normalize_axis input axis in
    let width = Shape.dim input axis in
    if width > Int.max_value / size
    then invalid_arg "Openxla.Op.all_gather: output dimension overflows";
    let dims =
      Iarray.mapi (Shape.dims_iarray input) ~f:(fun i d ->
        if i = axis then d * size else d)
    in
    ignore (check_dims (Shape.element_type input) dims : int);
    collective Raw.All_gather operand ~groups ~axis ~replicas
  ;;

  let reduce_scatter_sum ?groups operand ~axis ~replicas =
    ignore (group_size groups ~replicas : int);
    let axis = normalize_axis (shape operand) axis in
    collective Raw.Reduce_scatter_sum operand ~groups ~axis ~replicas
  ;;

  let all_to_all ?groups operand ~split_axis ~concat_axis ~replicas =
    let size = group_size groups ~replicas in
    let input = shape operand in
    let split_axis = normalize_axis input split_axis in
    let concat_axis = normalize_axis input concat_axis in
    if Shape.dim input split_axis % size <> 0
    then
      invalid_arg
        "Openxla.Op.all_to_all: split dimension must be divisible by the group size";
    if split_axis <> concat_axis && Shape.dim input concat_axis > Int.max_value / size
    then invalid_arg "Openxla.Op.all_to_all: output dimension overflows";
    collective Raw.All_to_all operand ~groups ~axis:split_axis ~concat_axis ~replicas
  ;;

  let collective_permute ?groups operand ~(targets @ local) =
    match groups with
    | None -> Raw.collective_permute operand ~targets
    | Some groups ->
      Raw.collective_permute
        operand
        ~targets:(Replica_groups.global_targets groups ~targets)
  ;;

  let iota builder ~axis shape =
    let axis = normalize_axis shape axis in
    let dtype = Shape.element_type shape in
    if Element_type.equal dtype Pred
    then invalid_arg "Openxla.Op.iota: expected a numeric type";
    Raw.iota builder (Element_type.to_int dtype) (Shape.dims_iarray shape) axis
  ;;

  let argsort operand ~axis ~descending =
    let input = shape operand in
    let axis = normalize_axis input axis in
    if Element_type.equal (Shape.element_type input) Pred
    then invalid_arg "Openxla.Op.argsort: expected a numeric input";
    ignore (check_dims S64 (Shape.dims_iarray input) : int);
    Raw.argsort operand axis descending
  ;;

  let dynamic_update_slice operand ~update ~(starts @ local) =
    Raw.dynamic_update_slice operand update starts
  ;;

  let indexed_shape input ~axis ~indices =
    let index_shape = shape indices in
    let type_ = Shape.element_type index_shape in
    if Shape.rank index_shape <> 1
       || not (Element_type.equal type_ S32 || Element_type.equal type_ S64)
    then invalid_arg "Openxla.Op: expected a vector of S32 or S64 indices";
    let size = Shape.dim input axis
    and count = Shape.num_elements index_shape in
    if size = 0 && count > 0 then invalid_arg "Openxla.Op: cannot index an empty axis";
    Shape.create_iarray
      (Shape.element_type input)
      (Iarray.init (Shape.rank input) ~f:(fun i ->
         if i = axis then count else Shape.dim input i))
  ;;

  let index_select op ~axis ~indices =
    let input = shape op in
    let axis = normalize_axis input axis in
    ignore (indexed_shape input ~axis ~indices);
    Raw.gather op axis indices
  ;;

  let index_add op ~axis ~indices ~updates =
    let input = shape op in
    let axis = normalize_axis input axis in
    if Element_type.equal (Shape.element_type input) Pred
    then invalid_arg "Openxla.Op.index_add: expected a numeric input";
    if not (Shape.equal (shape updates) (indexed_shape input ~axis ~indices))
    then
      invalid_arg
        "Openxla.Op.index_add: updates must match the indexed shape and element type";
    Raw.index_add op axis indices updates
  ;;

  let concatenate_iarray (operands @ local) ~axis =
    if Iarray.length operands = 0
    then invalid_arg "Openxla.Op.concatenate: expected at least one operand";
    let first = shape (Iarray.get operands 0) in
    let rank = Shape.rank first
    and axis = normalize_axis first axis in
    let size = ref (Shape.dim first axis) in
    for i = 1 to Iarray.length operands - 1 do
      let next = shape (Iarray.get operands i) in
      if Shape.rank next <> rank
         || not (Element_type.equal (Shape.element_type next) (Shape.element_type first))
      then
        invalid_arg
          "Openxla.Op.concatenate: operands must have the same rank and element type";
      for d = 0 to rank - 1 do
        if d <> axis && Shape.dim first d <> Shape.dim next d
        then invalid_arg "Openxla.Op.concatenate: non-concatenated dimensions must match"
      done;
      let length = Shape.dim next axis in
      if length > Int.max_value - !size
      then invalid_arg "Openxla.Op.concatenate: dimension overflow";
      size := !size + length
    done;
    let dims =
      Iarray.Local.init_with_globals rank ~f:(fun i ->
        if i = axis then !size else Shape.dim first i)
    in
    ignore (check_dims (Shape.element_type first) dims);
    Raw.concatenate operands axis
  ;;

  let concatenate operands ~axis = concatenate_iarray (Iarray.of_array operands) ~axis

  let reshape_iarray op (dims @ local) =
    ignore (check_dims (Shape.element_type (shape op)) dims);
    Raw.reshape op dims
  ;;

  let reshape op dims = reshape_iarray op (snapshot dims)

  (* Ranks are at most 16, so one immediate integer can track every axis. *)
  let[@zero_alloc] axes_mask ~rank (axes @ local) =
    if Iarray.length axes > rank then invalid_arg "Openxla: too many axes";
    let mask = ref 0 in
    for i = 0 to Iarray.length axes - 1 do
      let axis = Iarray.get axes i in
      if axis < 0 || axis >= rank then invalid_arg "Openxla: axis out of range";
      let bit = 1 lsl axis in
      if !mask land bit <> 0 then invalid_arg "Openxla: duplicate axis";
      mask := !mask lor bit
    done;
    !mask
  ;;

  let transpose_iarray op (axes @ local) =
    let rank = Shape.rank (shape op) in
    if Iarray.length axes <> rank
    then invalid_arg "Openxla: transpose needs one entry per axis";
    ignore (axes_mask ~rank axes);
    Raw.transpose op axes
  ;;

  let transpose op axes = transpose_iarray op (snapshot axes)

  let broadcast_in_dim_iarray op ~(dims @ local) ~(axes @ local) =
    let input_shape = shape op in
    ignore (check_dims (Shape.element_type input_shape) dims);
    if Iarray.length axes <> Shape.rank input_shape
    then invalid_arg "Openxla: broadcast needs one output axis per input axis";
    ignore (axes_mask ~rank:(Iarray.length dims) axes);
    for i = 1 to Iarray.length axes - 1 do
      if Iarray.get axes (i - 1) >= Iarray.get axes i
      then invalid_arg "Openxla: broadcast axes must be increasing"
    done;
    Raw.broadcast op dims axes
  ;;

  let broadcast_in_dim op ~dims ~axes =
    broadcast_in_dim_iarray op ~dims:(snapshot dims) ~axes:(snapshot axes)
  ;;

  let convert op dtype = Raw.convert op (Element_type.to_int dtype)
  let bitcast op dtype = Raw.bitcast op (Element_type.to_int dtype)

  let with_float_accumulator dtype op (f @ local) =
    match Element_type.float_accumulator dtype with
    | None -> invalid_arg "Openxla: expected floating-point input"
    | Some acc when Element_type.equal dtype acc -> f op
    | Some acc -> convert (f (convert op acc)) dtype
  ;;

  type reduction =
    | Sum
    | Prod
    | Min
    | Max
    | All
    | Any
    | Mean

  let reduce_iarray operation ?(keep_dims = false) op ~(axes @ local) =
    let input = shape op in
    let dtype = Shape.element_type input in
    let rank = Shape.rank input in
    let count = Iarray.length axes in
    if count > rank then invalid_arg "Openxla: too many axes";
    let negative = ref false in
    for i = 0 to count - 1 do
      if Iarray.get axes i < 0 then negative := true
    done;
    let axes =
      if not !negative
      then axes
      else
        Iarray.init count ~f:(fun i ->
          let axis = Iarray.get axes i in
          if axis < 0 then rank + axis else axis)
    in
    let mask = axes_mask ~rank axes in
    let apply code x = if mask = 0 then x else Raw.reduce code x axes in
    let result =
      match operation with
      | (All | Any) when not (Element_type.equal dtype Pred) ->
        invalid_arg "Openxla: logical reduction requires predicate input"
      | (Sum | Prod | Min | Max) when Element_type.equal dtype Pred ->
        invalid_arg "Openxla: convert predicate input to a numeric type"
      | Sum -> apply 0 op
      | Prod -> apply 1 op
      | Min -> apply 2 op
      | Max -> apply 3 op
      | All -> apply 4 op
      | Any -> apply 5 op
      | Mean -> with_float_accumulator dtype op (apply 6)
    in
    if (not keep_dims) || mask = 0
    then result
    else (
      let dims =
        Iarray.init rank ~f:(fun i ->
          if mask land (1 lsl i) <> 0 then 1 else Shape.dim input i)
      in
      ignore (check_dims dtype dims);
      Raw.reshape result dims)
  ;;

  let reduce operation ?keep_dims op ~axes =
    reduce_iarray operation ?keep_dims op ~axes:(snapshot axes)
  ;;

  let reduce_sum_iarray = reduce_iarray Sum
  let reduce_prod_iarray = reduce_iarray Prod
  let reduce_min_iarray = reduce_iarray Min
  let reduce_max_iarray = reduce_iarray Max
  let reduce_all_iarray = reduce_iarray All
  let reduce_any_iarray = reduce_iarray Any
  let reduce_mean_iarray = reduce_iarray Mean
  let reduce_sum = reduce Sum
  let reduce_prod = reduce Prod
  let reduce_min = reduce Min
  let reduce_max = reduce Max
  let reduce_all = reduce All
  let reduce_any = reduce Any
  let reduce_mean = reduce Mean

  let normalize ~logarithmic ?(axis = -1) op =
    let input = shape op in
    let dims = Shape.dims_iarray input
    and axes = Iarray.init (Shape.rank input) ~f:Fn.id in
    let expand x = broadcast_in_dim_iarray x ~dims ~axes in
    with_float_accumulator (Shape.element_type input) op (fun x ->
      let shifted =
        sub x (expand (reduce_max_iarray ~keep_dims:true x ~axes:[: axis :]))
      in
      let weights = exp shifted in
      let total = reduce_sum_iarray ~keep_dims:true weights ~axes:[: axis :] in
      match logarithmic with
      | true -> sub shifted (expand (log total))
      | false -> div weights (expand total))
  ;;

  let softmax = normalize ~logarithmic:false
  let log_softmax = normalize ~logarithmic:true

  let precision_code = function
    | `Default -> 0
    | `High -> 1
    | `Highest -> 2
  ;;

  let dot ?(precision = `Default) lhs rhs =
    Raw.dot ~precision:(precision_code precision) ~batched:false ~f32_output:false lhs rhs
  ;;

  let matmul_with ~f32_output ?(precision = `Default) lhs rhs =
    let precision = precision_code precision in
    let left = Shape.dims_iarray (shape lhs)
    and right = Shape.dims_iarray (shape rhs) in
    let l = Iarray.length left
    and r = Iarray.length right in
    if l = 0 || r = 0 then invalid_arg "Openxla.Op.matmul: scalar operand";
    let rank = Int.max l r in
    if rank <= 2
    then Raw.dot ~precision ~batched:false ~f32_output lhs rhs
    else (
      let m = if l = 1 then 1 else Iarray.get left (l - 2) in
      let k = Iarray.get left (l - 1) in
      let n = if r = 1 then 1 else Iarray.get right (r - 1) in
      if k <> Iarray.get right (if r = 1 then 0 else r - 2)
      then invalid_arg "Openxla.Op.matmul: contracting dimensions differ";
      (* Align batch axes from the right. A missing axis behaves like size 1. *)
      let batch_dim dims i =
        let j = i + Iarray.length dims - rank in
        if j < 0 then 1 else Iarray.get dims j
      in
      let batch =
        Iarray.init (rank - 2) ~f:(fun i ->
          match batch_dim left i, batch_dim right i with
          | 1, d | d, 1 -> d
          | a, b when a = b -> a
          | _ -> invalid_arg "Openxla.Op.matmul: incompatible batch dimensions")
      in
      let expand op input rows cols ~vector_axis =
        let dims = Iarray.append batch [: rows; cols :] in
        if Iarray.equal Int.equal dims input
        then op
        else (
          let len = Iarray.length input in
          let axes =
            if len = 1
            then [: vector_axis :]
            else Iarray.init len ~f:(fun i -> rank - len + i)
          in
          broadcast_in_dim_iarray op ~dims ~axes)
      in
      (* Broadcast vectors directly as a row on the left or a column on the right. Only
         the synthetic matrix dimension is removed afterwards. *)
      let a = expand lhs left m k ~vector_axis:(rank - 1) in
      let b = expand rhs right k n ~vector_axis:(rank - 2) in
      let result = Raw.dot ~precision ~batched:true ~f32_output a b in
      if l = 1
      then reshape_iarray result (Iarray.append batch [: n :])
      else if r = 1
      then reshape_iarray result (Iarray.append batch [: m :])
      else result)
  ;;

  let matmul = matmul_with ~f32_output:false
  let matmul_f32 = matmul_with ~f32_output:true

  module Ragged_dot = struct
    type op = t

    type t =
      { sizes : op
      ; rows : int
      ; groups : int
      }

    let of_ids builder ~groups ids =
      (* The GPU kernels use prefix sums as offsets. Build the lengths from a histogram so
         even malformed IDs always partition exactly [rows] rows. *)
      let input = shape ids in
      let rows =
        match Shape.dims_iarray input with
        | [: n :] when n > 0 && Element_type.equal (Shape.element_type input) S64 -> n
        | _ -> invalid_arg "Openxla.Op.Ragged_dot: expected a nonempty S64 vector"
      in
      if groups <= 0 || groups > 0x7fff_ffff || rows > 0x7fff_ffff
      then invalid_arg "Openxla.Op.Ragged_dot: expected positive 32-bit dimensions";
      let zero = scalar_s64 builder #0L in
      let indices = min (max ids zero) (scalar_s64 builder (I64.of_int (groups - 1))) in
      let fill n x = broadcast_in_dim_iarray x ~dims:[: n :] ~axes:[::] in
      let sizes =
        index_add
          (fill groups zero)
          ~axis:0
          ~indices
          ~updates:(fill rows (scalar_s64 builder #1L))
      in
      { sizes; rows; groups }
    ;;

    let apply mode { sizes; rows; groups } ~lhs ~rhs =
      let left = shape lhs in
      let right = shape rhs in
      let type_ = Shape.element_type left in
      if not
           (Element_type.equal type_ (Shape.element_type right)
            && (Element_type.equal type_ F32 || Element_type.equal type_ BF16))
      then invalid_arg "Openxla.Op.Ragged_dot: expected two F32 or two BF16 operands";
      let dims = Shape.dims_iarray in
      let valid op = Iarray.for_all (dims op) ~f:(fun n -> n > 0 && n <= 0x7fff_ffff) in
      if not (valid left && valid right)
      then invalid_arg "Openxla.Op.Ragged_dot: expected positive 32-bit dimensions";
      let code =
        match mode, dims left, dims right with
        | `Matmul, [: n; d :], [: e; k; _ :] when n = rows && d = k && e = groups -> 0
        | `Transposed, [: n; d :], [: e; _; k :] when n = rows && d = k && e = groups -> 1
        | `Outer_sum, [: n; _ :], [: m; _ :] when n = rows && m = rows -> 2
        | _ ->
          invalid_arg "Openxla.Op.Ragged_dot: incompatible matrix or group dimensions"
      in
      Raw.ragged_dot ~mode:code ~sizes ~lhs ~rhs
    ;;

    let matmul = apply `Matmul
    let matmul_transposed = apply `Transposed
    let outer_sum = apply `Outer_sum
  end
end

module Computation = struct
  type t = Raw.computation

  type alias = Op.alias =
    { parameter : int
    ; output : int
    }

  let to_hlo_text = Raw.hlo_text
  let while_loop ~(init @ local) ~condition ~body = Raw.while_loop condition body init

  let conditional
    ~predicate
    ~on_true:((yes, left) @ local)
    ~on_false:((no, right) @ local)
    =
    Raw.conditional predicate yes left no right
  ;;

  let build ?(aliases = []) root =
    Raw.computation (stack_ [: root :]) false (Iarray.Local.of_list aliases) [@nontail]
  ;;

  let tuple_iarray ?(aliases @ local = [::]) (roots @ local) =
    if Iarray.is_empty roots then invalid_arg "Openxla: empty output tuple";
    Raw.computation roots true aliases
  ;;

  let tuple ?(aliases = []) roots =
    tuple_iarray
      ~aliases:(Iarray.Local.of_list aliases)
      (Iarray.of_array roots) [@nontail]
  ;;
end

module Executable = struct
  type t = Raw.executable

  let compile client computation = Raw.compile ~replicated:false client computation

  let compile_replicated client computation =
    Raw.compile ~replicated:true client computation
  ;;

  let run_replicated executable (arguments @ local) =
    Raw.execute_replicated ~asynchronous:false executable arguments []
  ;;

  (* Keep each handle rooted even if the caller mutates its argument array while execution
     releases the runtime lock. *)
  let run_iarray executable (arguments @ local) = Raw.execute executable arguments []
  let run executable arguments = run_iarray executable (Iarray.of_array arguments)

  let owned_results (outputs : Buffer.t array) : Buffer.t list @ unique =
    (* A fresh private result array owns each slot exactly once. [Array.fold_right]
       aliases its accumulator, so keep this list unique as we build it. *)
    let rec collect i (acc @ unique) : Buffer.t list @ unique =
      if i < 0 then acc else collect (i - 1) ({ Raw.handle = outputs.(i).handle } :: acc)
    in
    collect (Array.length outputs - 1) []
  ;;

  let run_owned executable (arguments @ local) : Buffer.t list @ unique =
    owned_results (run_iarray executable arguments)
  ;;

  type argument = Raw.argument =
    | Borrow of Buffer.t @@ aliased
    | Donate of Buffer.t

  let release_donors (arguments @ local) =
    [%template List.iter [@mode local]] arguments ~f:(function
      | Borrow _ -> ()
      | Donate b -> Raw.buffer_release b)
  ;;

  let submit ~asynchronous executable (arguments @ local unique) : Buffer.t list @ unique =
    (* Validation can raise before the adapter retires the donor slots. The private
       release is idempotent and never touches a borrowed slot. *)
    let outputs =
      Stdlib.Fun.protect
        ~finally:(fun () -> release_donors arguments [@nontail])
        (fun () -> Raw.execute ~asynchronous executable [::] arguments [@nontail])
    in
    owned_results outputs
  ;;

  let run_donating = submit ~asynchronous:false
  let run_donating_async = submit ~asynchronous:true

  let submit_replicated ~asynchronous executable (arguments @ local unique)
    : Buffer.t list list @ unique
    =
    let outputs =
      Stdlib.Fun.protect
        ~finally:(fun () ->
          [%template List.iter [@mode local]] arguments ~f:release_donors [@nontail])
        (fun () ->
          Raw.execute_replicated ~asynchronous executable [::] arguments [@nontail])
    in
    let rec collect i (acc @ unique) : Buffer.t list list @ unique =
      if i < 0 then acc else collect (i - 1) (owned_results outputs.(i) :: acc)
    in
    collect (Array.length outputs - 1) []
  ;;

  let run_replicated_donating = submit_replicated ~asynchronous:false
  let run_replicated_donating_async = submit_replicated ~asynchronous:true

  let run_in (scope @ local) executable (arguments @ local) =
    let outputs = run_iarray executable arguments in
    exclave_
    Iarray.Local.init_with_globals (Array.length outputs) ~f:(fun i ->
      Buffer.register scope outputs.(i))
  ;;

  let run_map
    ?(donate_inputs = false)
    executable
    ~(inputs @ local once)
    ~(f : (int -> Buffer.t @ local -> 'a) @ local)
    =
    let outputs =
      Buffer.with_scope (fun scope ->
        let arguments = inputs scope in
        match donate_inputs with
        | false -> run_iarray executable arguments [@nontail]
        | true ->
          (* The callback has finished. Only handles registered with this specific scope
             are ours to give away, even for nested scopes. *)
          let _, mixed =
            Iarray.Local.fold_right
              arguments
              ~init:(scope.owned, [])
              ~f:(fun b (owned, args) -> exclave_
                (* Uploads in argument order are registered in reverse order. *)
                match owned with
                | x :: xs when phys_equal x b -> xs, Donate b :: args
                | _ ->
                  let arg =
                    if List.exists scope.owned ~f:(fun x -> phys_equal x b)
                    then Donate b
                    else Borrow b
                  in
                  owned, arg :: args)
          in
          Raw.execute executable [::] mixed [@nontail])
    in
    (* Only the callback borrows these fresh handles. On failure release the current
       output and all outputs that have not yet been visited. *)
    let next = ref 0 in
    Stdlib.Fun.protect
      ~finally:(fun () ->
        for i = !next to Array.length outputs - 1 do
          Raw.buffer_release outputs.(i)
        done)
      (fun () ->
        Iarray.init (Array.length outputs) ~f:(fun i ->
          let result = f i outputs.(i) in
          Raw.buffer_release outputs.(i);
          next := i + 1;
          result)
        [@nontail]) [@nontail]
  ;;
end
