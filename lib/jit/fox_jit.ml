open! Core
open! Fox_core

let tensor_of_buffer (buffer @ local) ~shape =
  match Shape.type_ shape with
  | T Float ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.float64
    |> Tensor.Private.of_float_bigarray
    |> Tensor.of_typed
  | T Float32 ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.float32
    |> Tensor.Private.of_float32_bigarray
    |> Tensor.of_typed
  | T Bool ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.char
    |> Tensor.Private.of_char_bigarray
    |> Tensor.of_typed
  | T Int64 ->
    Openxla.Buffer.to_bigarray buffer ~kind:Bigarray.int64
    |> Tensor.Private.of_int64_bigarray
    |> Tensor.of_typed
;;

let buffer_of_tensor client (Tensor.T tensor) : Openxla.Buffer.t @ unique =
  match Tensor.Typed.type_ tensor with
  | Float -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_bigarray tensor)
  | Float32 ->
    Openxla.Buffer.of_bigarray client (Tensor.Private.to_float32_bigarray tensor)
  | Bool -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_char_bigarray tensor)
  | Int64 -> Openxla.Buffer.of_bigarray client (Tensor.Private.to_int64_bigarray tensor)
;;

module Transfers = struct
  type t =
    { mutable uploads : int
    ; mutable downloads : int
    ; mutable uploaded_elements : int
    ; mutable downloaded_elements : int
    ; mutable donations : int
    }
  [@@deriving fields ~getters, sexp_of]

  let create () =
    { uploads = 0
    ; downloads = 0
    ; uploaded_elements = 0
    ; downloaded_elements = 0
    ; donations = 0
    }
  ;;

  let elements shape = Iarray.fold (Shape.dims shape) ~init:1 ~f:( * )

  let upload t shape =
    t.uploads <- t.uploads + 1;
    t.uploaded_elements <- t.uploaded_elements + elements shape
  ;;

  let download t ~shape (buffer @ local) =
    let tensor = tensor_of_buffer buffer ~shape in
    t.downloads <- t.downloads + 1;
    t.downloaded_elements <- t.downloaded_elements + elements shape;
    tensor
  ;;
end

module Device = struct
  type state =
    | Live of Openxla.Buffer.t @@ many
    | Donated
    | Released

  type t =
    { client : Openxla.Client.t
    ; state : state Unique.Ref.t
    }

  type Value.Private.buffer += Xla of t

  let get value =
    match Value.Private.buffer value with
    | None -> None
    | Some (Xla t) -> Some t
    | Some _ -> invalid_arg "Fox: incompatible device backend"
  ;;

  let unavailable = function
    | Released -> invalid_arg "Fox: device value has been released"
    | Donated -> invalid_arg "Fox: device value has been donated"
    | Live _ -> assert false
  ;;

  let retain t : Openxla.Buffer.t @ unique =
    match Unique.Ref.exchange t.state Released with
    | Live b ->
      (match Openxla.Buffer.retain (borrow_ b) with
       | borrowed ->
         Unique.Ref.set t.state (Live b);
         borrowed
       | exception exn ->
         Unique.Ref.set t.state (Live b);
         raise exn)
    | Donated ->
      Unique.Ref.set t.state Donated;
      unavailable Donated
    | Released -> unavailable Released
  ;;

  let consume t ~donate =
    let state =
      match donate with
      | true -> Donated
      | false -> Released
    in
    match Unique.Ref.exchange t.state state with
    | Live b -> Openxla.Buffer.release b
    | Donated ->
      Unique.Ref.set t.state Donated;
      if donate then unavailable Donated
    | Released ->
      Unique.Ref.set t.state Released;
      if donate then unavailable Released
  ;;

  let create client ~shape ~transfers (buffer @ unique) =
    let state = Unique.Ref.make (Live buffer) in
    let t = { client; state } in
    let download () =
      Openxla.Buffer.with_release (retain t) (Transfers.download transfers ~shape)
    in
    Value.Private.of_buffer ~shape ~buffer:(Xla t) ~download
  ;;
end

let constant builder (Tensor.T tensor) =
  match Tensor.Typed.type_ tensor with
  | Float -> Openxla.Op.constant builder (Tensor.Private.to_bigarray tensor)
  | Float32 -> Openxla.Op.constant builder (Tensor.Private.to_float32_bigarray tensor)
  | Bool -> Openxla.Op.constant builder (Tensor.Private.to_char_bigarray tensor)
  | Int64 -> Openxla.Op.constant builder (Tensor.Private.to_int64_bigarray tensor)
;;

let parameter builder ~index ~name shape =
  let element_type : Openxla.Element_type.t =
    match Shape.type_ shape with
    | T Float -> F64
    | T Float32 -> F32
    | T Bool -> Pred
    | T Int64 -> S64
  in
  let xla_shape = Openxla.Shape.create_iarray element_type (Shape.dims shape) in
  Openxla.Op.parameter builder ~index ~name xla_shape, shape
;;

(* Forward a possible input buffer along shape-preserving elementwise operations.
   Requiring one consumer per step prevents two outputs claiming the same buffer and
   avoids forcing copies when another branch still needs the original data. *)
let donation_aliases (expr : _ Expr.t) =
  let uses = Hashtbl.create (module Expr.Var) in
  let count = function
    | Expr.Atom.Var var -> Hashtbl.incr uses var
    | Value _ -> ()
  in
  List.iter expr.equations ~f:(fun { op; _ } ->
    match op with
    | Binary (_, Var x, Var y) when Expr.Var.equal x y ->
      (* For example, [x * x] reads the same element twice in one operation. *)
      Hashtbl.incr uses x
    | _ -> List.iter (Op.to_list op) ~f:count);
  let outputs = Nonempty_list.to_list expr.return_vals in
  List.iter outputs ~f:count;
  let donors = Hashtbl.create (module Expr.Var) in
  let offer var parameter =
    match Hashtbl.find uses var with
    | Some 1 -> Hashtbl.set donors ~key:var ~data:parameter
    | _ -> ()
  in
  List.iteri
    (expr.parameters @ Map.keys expr.consts)
    ~f:(fun parameter var ->
      let dims = Expr.Var.dims var in
      if not (Iarray.is_empty dims || Iarray.mem dims 0 ~equal:Int.equal)
      then offer var parameter);
  List.iter expr.equations ~f:(fun { var; op } ->
    match op with
    | Unary _ | Binary _ | Select _ ->
      List.find_map (Op.to_list op) ~f:(function
        | Var input when Shape.equal input.shape var.shape -> Hashtbl.find donors input
        | _ -> None)
      |> Option.iter ~f:(offer var)
    | Matmul _
    | Transpose _
    | Permute _
    | Sum _
    | Max _
    | Min _
    | Broadcast _
    | Reshape _
    | Slice _
    | Concat _
    | Gather _
    | Scatter_add _ -> ());
  List.filter_mapi outputs ~f:(fun output -> function
    | Value _ -> None
    | Var var ->
      Option.map (Hashtbl.find donors var) ~f:(fun parameter ->
        { Openxla.Computation.parameter; output }))
;;

(* The same IDs may occur in a gather and its transpose. Check them once against the
   smallest axis size, including on cache hits. *)
let index_bounds (expr : Value.t Expr.t) =
  let add bounds indices size =
    match (indices : Value.t Expr.Atom.t) with
    | Var var ->
      Map.update bounds var ~f:(function
        | None -> size
        | Some n -> Int.min size n)
    | Value value ->
      Tensor.check_indices_exn (Value.to_tensor_exn value) ~size;
      bounds
  in
  List.fold expr.equations ~init:Expr.Var.Map.empty ~f:(fun bounds { op; var = _ } ->
    match Op.index_bound op ~dims:Expr.Atom.dims with
    | Some (indices, size) -> add bounds indices size
    | None -> bounds)
;;

let index_vector (indices, shape) =
  let dims = Shape.dims shape in
  let length = Iarray.fold dims ~init:1 ~f:( * ) in
  let vector =
    match Iarray.length dims with
    | 1 -> indices
    | _ -> Openxla.Op.reshape_iarray indices [: length :]
  in
  vector, length
;;

let index_limit builder ~length n =
  Openxla.Op.broadcast_in_dim_iarray
    (Openxla.Op.scalar_s64 builder (Int64.of_int n))
    ~dims:[: length :]
    ~axes:[::]
;;

(* Validate the original indices separately from the numerical operations. All checks for
   device-computed indices share one extra scalar output. *)
let indices_valid ~builder ~env bounds =
  let module X = Openxla.Op in
  Map.to_alist bounds
  |> List.map ~f:(fun (var, size) ->
    let ids, length = index_vector (Map.find_exn env var) in
    let limit = index_limit builder ~length in
    X.bit_and (X.ge ids (limit 0)) (X.lt ids (limit size))
    |> X.reduce_all_iarray ~axes:[: 0 :])
  |> List.reduce ~f:X.bit_and
;;

let xla_subcomp
  ?(aliases = [])
  (expr : Value.t Expr.t)
  arguments
  ~const_ops
  ~builder
  ~bounds
  =
  let { Expr.parameters; equations; return_vals; _ } = expr in
  let env =
    List.zip_exn parameters arguments
    |> Expr.Var.Map.of_alist_exn
    |> Map.merge_disjoint_exn const_ops
  in
  let read_atom (atom : Value.t Expr.Atom.t) ~env =
    match atom with
    | Var var -> Map.find_exn env var
    | Value value ->
      let tensor = Value.to_tensor_exn value in
      constant builder tensor, Tensor.shape tensor
  in
  let reduction_axes shape = function
    | `All -> exclave_ Iarray.Local.init (Iarray.length (Shape.dims shape)) ~f:Fn.id
    | `Just dims -> exclave_ Iarray.Local.of_list (Nonempty_list.to_list dims)
  in
  (* OpenXLA's fast CPU min/max can discard a NaN in either operand. Preserve the NaN on
     each affected element or reduction slice, as the other backends do. *)
  let not_nan x = Openxla.Op.eq x x in
  let scalar var x =
    match Type.Packed.float_exn (Expr.Var.shape var).type_ with
    | Float -> Openxla.Op.scalar_f64 builder x
    | Float32 -> Openxla.Op.scalar_f32 builder x
  in
  let propagate_nan var ~valid result =
    let nan =
      Openxla.Op.broadcast_in_dim_iarray
        (scalar var Float.nan)
        ~dims:(Expr.Var.dims var)
        ~axes:[::]
    in
    Openxla.Op.select ~mask:valid ~on_true:result ~on_false:nan
  in
  let reduce_extremum var (value, shape) ~dims ~keep_dims ~kind =
    let axes = reduction_axes shape dims in
    let valid = Openxla.Op.reduce_all_iarray (not_nan value) ~axes ~keep_dims in
    propagate_nan
      var
      ~valid
      (match kind with
       | `Max -> Openxla.Op.reduce_max_iarray value ~axes ~keep_dims
       | `Min -> Openxla.Op.reduce_min_iarray value ~axes ~keep_dims)
  in
  let env =
    List.fold equations ~init:env ~f:(fun env { var; op } ->
      let op = Op.map op ~f:(read_atom ~env) in
      let xla_op =
        match op with
        | Unary (kind, (a, _)) ->
          let f =
            match kind with
            | Neg -> Openxla.Op.neg
            | Sin -> Openxla.Op.sin
            | Cos -> Openxla.Op.cos
            | Sqrt -> Openxla.Op.sqrt
            | Exp -> Openxla.Op.exp
            | Log -> Openxla.Op.log
            | Sigmoid -> Openxla.Op.sigmoid
          in
          f a
        | Binary (kind, (a, _), (b, _)) ->
          let extremum result =
            propagate_nan var ~valid:(Openxla.Op.bit_and (not_nan a) (not_nan b)) result
          in
          (match kind with
           | Add -> Openxla.Op.add a b
           | Sub -> Openxla.Op.sub a b
           | Mul -> Openxla.Op.mul a b
           | Div -> Openxla.Op.div a b
           | Maximum -> extremum (Openxla.Op.max a b)
           | Minimum -> extremum (Openxla.Op.min a b)
           | Eq -> Openxla.Op.eq a b
           | Gt -> Openxla.Op.gt a b
           | Lt -> Openxla.Op.lt a b)
        | Select { mask = mask, _; on_true = on_true, _; on_false = on_false, _ } ->
          Openxla.Op.select ~mask ~on_true ~on_false
        | Matmul ((a, _), (b, _)) -> Openxla.Op.matmul a b
        | Transpose (a, shape) ->
          let rank = Iarray.length (Shape.dims shape) in
          Openxla.Op.transpose_iarray a (Op.transpose_axes ~rank)
        | Permute { value = a, _; axes } -> Openxla.Op.transpose_iarray a axes
        | Sum { value = value, in_shape; dims; keep_dims } ->
          Openxla.Op.reduce_sum_iarray
            value
            ~axes:(reduction_axes in_shape dims)
            ~keep_dims
        | Max { value; dims; keep_dims } ->
          reduce_extremum var value ~dims ~keep_dims ~kind:`Max
        | Min { value; dims; keep_dims } ->
          reduce_extremum var value ~dims ~keep_dims ~kind:`Min
        | Broadcast { value = value, in_shape; dims = out_dims } ->
          let rank = Iarray.length (Shape.dims in_shape) in
          let padding = Iarray.length out_dims - rank in
          let axes = Iarray.Local.init rank ~f:(fun i -> padding + i) in
          Openxla.Op.broadcast_in_dim_iarray value ~dims:out_dims ~axes
        | Reshape { value = value, in_shape; dims } ->
          (* Resolve -1 using Fox's shape rules before passing dimensions to OpenXLA. *)
          let shape = Op.infer_shape_exn (Reshape { value = in_shape; dims }) in
          Openxla.Op.reshape_iarray value (Shape.dims shape)
        | Slice { value = value, in_shape; dim; start; stop } ->
          let dims = Shape.dims in_shape in
          let dim = Op.normalize_dim dims dim |> ok_exn in
          let starts =
            Iarray.Local.init (Iarray.length dims) ~f:(fun i ->
              if i = dim then start else 0)
          in
          let limits =
            Iarray.Local.mapi dims ~f:(fun i n -> if i = dim then stop else n)
          in
          Openxla.Op.slice_iarray value ~starts ~limits
        | Concat { values; dim } ->
          Openxla.Op.concatenate
            (Nonempty_list.map values ~f:fst |> Nonempty_list.to_array)
            ~axis:dim
        | Gather { value = value, _; dim; indices } ->
          let vector, _ = index_vector indices in
          let slices = Openxla.Op.index_select value ~axis:dim ~indices:vector in
          Openxla.Op.reshape_iarray slices (Expr.Var.dims var)
        | Scatter_add { value = updates, _; dim; indices; size } ->
          let dims = Expr.Var.dims var in
          let dim = Op.normalize_dim dims dim |> ok_exn in
          let vector, length = index_vector indices in
          (* XLA gathers clamp, while XLA scatters discard out-of-range updates. Clamp
             before scattering to make the operations adjoints. *)
          let clamped =
            match length with
            | 0 -> vector
            | _ ->
              let limit = index_limit builder ~length in
              Openxla.Op.max vector (limit 0) |> Openxla.Op.min (limit (size - 1))
          in
          let updates = Openxla.Op.reshape_iarray updates (Iarray.set dims dim length) in
          let zeros =
            Openxla.Op.broadcast_in_dim_iarray (scalar var 0.) ~dims ~axes:[::]
          in
          Openxla.Op.index_add zeros ~axis:dim ~indices:clamped ~updates
      in
      let shape = Op.map op ~f:snd |> Op.infer_shape_exn in
      Map.add_exn env ~key:var ~data:(xla_op, shape))
  in
  let ops, shapes =
    Nonempty_list.map return_vals ~f:(fun atom -> read_atom atom ~env)
    |> Nonempty_list.to_list
    |> List.unzip
  in
  let ops, shapes =
    match indices_valid ~builder ~env bounds with
    | None -> ops, shapes
    | Some valid -> ops @ [ valid ], shapes @ [ { Shape.dims = [::]; type_ = T Bool } ]
  in
  Openxla.Computation.tuple ~aliases (Array.of_list ops), shapes
;;

(* One CPU client serves every compilation. A client owns a thread pool sized to the
   host's core count that is only released when the GC finalizes it, so creating one per
   compilation accumulates threads (thousands on a many-core host) between collections. *)
let default_client = lazy (Openxla.Client.cpu ())

let client_or_default = function
  | None -> Lazy.force default_client
  | Some client -> client
;;

let release value = Option.iter (Device.get value) ~f:(Device.consume ~donate:false)
let is_device value = Option.is_some (Device.get value)

(* The binding charges native buffer sizes to the OCaml GC. Device allocators can still
   run short before a major cycle finishes. Collect after 128 MiB of growth above the last
   live set, so a large stable model does not force a GC per step. *)
let pressure_check client =
  match Openxla.Client.bytes_in_use client with
  | None -> Fn.ignore
  | Some _ ->
    let live = ref 0L in
    fun () ->
      (match Openxla.Client.bytes_in_use client with
       | None -> ()
       | Some used ->
         if Int64.(used - !live >= 134_217_728L)
         then (
           Gc.full_major ();
           live := Option.value (Openxla.Client.bytes_in_use client) ~default:used)
         else live := Int64.min used !live)
;;

let retry_allocation (f : unit -> 'a @ unique) : 'a @ unique =
  match f () with
  | exception Openxla.Error message
    when String.is_prefix message ~prefix:"RESOURCE_EXHAUSTED:" ->
    Gc.full_major ();
    f ()
  | x -> x
;;

let prepare client ~transfers value : Openxla.Buffer.t @ unique =
  match Device.get value with
  | Some device ->
    if not (phys_equal client device.client)
    then invalid_arg "Fox: device value belongs to a different OpenXLA client";
    Device.retain device
  | None ->
    let tensor = Value.to_tensor_exn value in
    let buffer = buffer_of_tensor client tensor in
    Transfers.upload transfers (Value.shape value);
    buffer
;;

let device_put ?client ?(transfers = Transfers.create ()) value =
  let client = client_or_default client in
  let buffer = retry_allocation (fun () -> prepare client ~transfers value) in
  Device.create client ~shape:(Value.shape value) ~transfers buffer
;;

(* Prepare every argument before relinquishing any owner. Retaining an input keeps
   ordinary values live. For donated values the remaining handle belongs to the execution,
   so PJRT can reuse storage unless another owner still needs it. *)
let arguments client ~transfers values ~donors =
  let rec loop = function
    | [] ->
      List.iter donors ~f:(Device.consume ~donate:true);
      ([] : Openxla.Executable.argument list @ unique)
    | value :: rest ->
      let buffer = prepare client ~transfers value in
      (match loop rest with
       | tail -> Openxla.Executable.Donate buffer :: tail
       | exception exn ->
         Openxla.Buffer.release buffer;
         raise exn)
  in
  loop values
;;

let rec release_buffers (buffers @ unique) =
  match buffers with
  | [] -> ()
  | b :: rest ->
    Openxla.Buffer.release b;
    release_buffers rest
;;

let results client ~transfers ~result ~shapes ~checked (buffers @ unique) =
  let download shape (buffer @ unique) =
    Openxla.Buffer.with_release buffer (Transfers.download transfers ~shape)
  in
  let rec loop i acc (buffers @ unique) =
    match buffers with
    | [] -> List.rev acc
    | b :: rest ->
      let shape = Iarray.get shapes i in
      (match
         if checked && i = Iarray.length shapes - 1
         then (
           if not (Tensor.item_exn Bool (download shape b))
           then invalid_arg "Fox: index out of bounds";
           acc)
         else (
           if Option.is_some (Openxla.Buffer.donated_parameter (borrow_ b))
           then transfers.donations <- transfers.donations + 1;
           let value =
             match result with
             | `Host -> Value.of_tensor (download shape b)
             | `Device -> Device.create client ~shape ~transfers b
           in
           value :: acc)
       with
       | acc -> loop (i + 1) acc rest
       | exception exn ->
         release_buffers rest;
         List.iter acc ~f:release;
         raise exn)
  in
  loop 0 [] buffers
;;

(* An explicit weight update can reuse its input even when differentiation reads that
   weight on several paths. The compiler decides when reuse is safe. *)
let aliases_with_donors expr donors =
  let inferred = donation_aliases expr in
  let rec assign donors available =
    match donors with
    | [] -> []
    | parameter :: rest ->
      let input = List.nth_exn expr.Expr.parameters parameter in
      (match
         List.find available ~f:(fun (_, output) ->
           Shape.equal (Expr.Var.shape input) (Expr.Atom.shape output))
       with
       | None -> assign rest available
       | Some (output, _) ->
         let available = List.filter available ~f:(fun (index, _) -> index <> output) in
         { Openxla.Computation.parameter; output } :: assign rest available)
  in
  match donors with
  | [] -> inferred
  | _ ->
    (* Prefer an existing single-use path over an arbitrary output of the same shape. *)
    let selected, other =
      List.partition_tf inferred ~f:(fun alias ->
        List.mem donors alias.parameter ~equal:Int.equal)
    in
    let unpaired =
      List.filter donors ~f:(fun i ->
        not (List.exists selected ~f:(fun a -> a.parameter = i)))
    in
    let available =
      List.filter_mapi (Nonempty_list.to_list expr.return_vals) ~f:(fun i output ->
        if List.exists selected ~f:(fun a -> a.output = i) then None else Some (i, output))
    in
    let extra = assign unpaired available in
    selected
    @ extra
    @ List.filter other ~f:(fun a ->
      not (List.exists extra ~f:(fun paired -> paired.output = a.output)))
;;

let compile ?client ?(print_hlo = false) ~donors ~bounds (expr : Value.t Expr.t) =
  (* A fresh builder per compilation. An XLA builder records its first error and replays
     it from every subsequent [build], so a single process-global builder would let one
     failed compilation poison every later (even unrelated, valid) one. *)
  let builder = Openxla.Builder.create "xla_call" in
  let xla_params =
    List.mapi expr.parameters ~f:(fun index { name; shape } ->
      parameter builder ~index ~name shape)
  in
  (* Hoisted constants become XLA parameters (after the real parameters), supplied per
     call at execution time rather than baked in, so one compiled executable serves any
     constant values of the same structure. Their shapes come from the const vars, so
     compilation depends only on the structure, not the values. *)
  let num_params = List.length expr.parameters in
  let const_ops =
    Map.to_alist expr.consts
    |> List.mapi ~f:(fun i (var, _value) ->
      ( var
      , parameter
          builder
          ~index:(num_params + i)
          ~name:(Expr.Var.name var)
          (Expr.Var.shape var) ))
    |> Expr.Var.Map.of_alist_exn
  in
  let aliases = aliases_with_donors expr donors in
  let computation, out_shapes =
    xla_subcomp ~aliases expr xla_params ~const_ops ~builder ~bounds
  in
  if print_hlo
  then Openxla.Computation.to_hlo_text computation |> String.strip |> print_endline;
  let client = client_or_default client in
  let executable = Openxla.Executable.compile client computation in
  let shapes = Iarray.of_list out_shapes in
  let checked = not (Map.is_empty bounds) in
  let check_pressure = pressure_check client in
  fun ~transfers ~result inputs consts ->
    check_pressure ();
    let donors =
      List.map donors ~f:(fun i ->
        match Device.get (List.nth_exn inputs i) with
        | Some d -> d
        | None -> invalid_arg "Fox: donation requires a device value")
    in
    let prepare () : Openxla.Executable.argument list @ unique =
      arguments client ~transfers (inputs @ consts) ~donors
    in
    (* A failed execution may already have consumed its donors. With explicit donation
       only preparation can be safely retried. *)
    let buffers =
      match donors with
      | [] ->
        retry_allocation (fun () ->
          Openxla.Executable.run_donating executable (prepare ()))
      | _ -> Openxla.Executable.run_donating executable (retry_allocation prepare)
    in
    results client ~transfers ~result ~shapes ~checked buffers
;;

(* Validate host IDs before any upload or donation. Only device variables need the extra
   scalar result. The locations of those checks are part of the program key. *)
let check_host_indices expr inputs consts =
  let bounds = index_bounds expr in
  if Map.is_empty bounds
  then bounds
  else (
    let remove_checked bounds var value =
      match Map.find bounds var with
      | Some size when not (is_device value) ->
        Tensor.check_indices_exn (Value.to_tensor_exn value) ~size;
        Map.remove bounds var
      | None | Some _ -> bounds
    in
    let bounds = List.fold2_exn expr.parameters inputs ~init:bounds ~f:remove_checked in
    List.fold2_exn (Map.keys expr.consts) consts ~init:bounds ~f:remove_checked)
;;

let compile_for_host ?client ?print_hlo ~bounds expr =
  let run = compile ?client ?print_hlo ~donors:[] ~bounds expr in
  fun args consts ->
    run
      ~transfers:(Transfers.create ())
      ~result:`Host
      (List.map args ~f:Value.of_tensor)
      (List.map consts ~f:Value.of_tensor)
    |> List.map ~f:Value.to_tensor_exn
;;

let xla_callable ?client ?print_hlo expr =
  let run = compile_for_host ?client ?print_hlo ~bounds:(index_bounds expr) expr in
  Staged.stage (fun args consts -> run args consts |> Nonempty_list.of_list_exn)
;;

module For_testing = struct
  let compile_unchecked ?client expr =
    let run = compile_for_host ?client ~bounds:Expr.Var.Map.empty expr in
    fun args consts -> run args consts |> Iarray.of_list
  ;;
end

module Structure = struct
  type t = unit Expr.t * int list * Expr.Var.t list [@@deriving compare, hash, sexp_of]
end

let donor_positions inputs selected =
  List.map selected ~f:(fun value ->
    match List.findi inputs ~f:(fun _ input -> phys_equal value input) with
    | None -> invalid_arg "Fox: only inputs can be donated"
    | Some (index, _) -> index)
  |> List.dedup_and_sort ~compare:Int.compare
;;

(* [jit] returns a reusable function that traces [f] on every call and reuses a compiled
   executable cached by the program's [Structure.t] (the traced [expr] with all values
   erased). Because constants are fed as runtime parameters, one executable serves every
   call that shares a structure, and each call supplies its own constants - so even a
   closure whose captured constants change reuses the executable and still gets correct
   results.

   This is the autodidax model (re-trace every call, cache only the compilation), rather
   than keying on input shapes to skip re-tracing (real JAX). The structure key stays
   sound even if value-dependent control flow is ever added, since distinct programs get
   distinct keys. *)
let jit
  (type in_ out)
  (module In : Treeable_intf.S with type t = in_)
  (module Out : Treeable_intf.S with type t = out)
  ?client
  ?print_hlo
  ?(result = `Device)
  ?(donate = fun _ -> [])
  ?(transfers = Transfers.create ())
  ~f
  ()
  : (in_ -> out) Staged.t
  =
  let cache = Hashtbl.create (module Structure) in
  Staged.stage (fun input ->
    let input_tree = In.tree_of_t input in
    let in_tree_def = Value_tree.to_def input_tree in
    let inputs = Value_tree.flatten input_tree in
    let donors = donor_positions inputs (donate input) in
    let expr = build_expr (module In) (module Out) ~f ~in_tree_def in
    let consts = Map.data expr.consts in
    let bounds = check_host_indices expr inputs consts in
    let callable =
      Hashtbl.find_or_add
        cache
        (Expr.map expr ~f:(fun _ -> ()), donors, Map.keys bounds)
        ~default:(fun () -> compile ?client ?print_hlo ~donors ~bounds expr)
    in
    let outputs = callable ~transfers ~result inputs consts in
    match Value_tree.unflatten outputs ~def:expr.out_tree_def |> Out.t_of_tree with
    | result -> result
    | exception exn ->
      List.iter outputs ~f:release;
      raise exn)
;;

let jit' ?client ?print_hlo ?result ?donate ?transfers ~f () =
  jit (module Value) (module Value) ?client ?print_hlo ?result ?donate ?transfers ~f ()
;;

let foo x = Value.O.(x * (x + Value.of_float 3.))

let%expect_test "jit'" =
  (* Suppresses noisy XLA log message *)
  Core_unix.putenv ~key:"TF_CPP_MIN_LOG_LEVEL" ~data:"2";
  Staged.unstage (jit' ~print_hlo:true ~f:foo ()) (Value.of_float 2.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      c_0.1 = f64[] parameter(1)
      add.1 = f64[] add(v_0.1, c_0.1)
      multiply.1 = f64[] multiply(v_0.1, add.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    (Tensor 10 Float)
    |}];
  (* Two-argument function *)
  Staged.unstage
    (jit
       ~print_hlo:true
       (module Treeable.Tuple2 (Value) (Value))
       (module Value)
       ~f:(fun (a, b) -> Value.O.(Value.sin a * Value.cos b))
       ())
    (Value.of_float 2., Value.of_float 3.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      sine.1 = f64[] sine(v_0.1)
      v_1.1 = f64[] parameter(1)
      cosine.1 = f64[] cosine(v_1.1)
      multiply.1 = f64[] multiply(sine.1, cosine.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    (Tensor -0.90019762973551742 Float)
    |}]
;;

let%expect_test "jit and matmul" =
  let a = Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ] |> Value.of_tensor in
  let b = Tensor.of_list2_exn Float [ [ 5.; 6. ]; [ 7.; 8. ] ] |> Value.of_tensor in
  Staged.unstage
    (jit
       ~print_hlo:true
       (module Treeable.Tuple2 (Value) (Value))
       (module Value)
       ~f:(fun (a, b) -> Value.matmul a b)
       ())
    (a, b)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[2,2]{1,0}, f64[2,2]{1,0})->(f64[2,2]{1,0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      v_1.1 = f64[2,2]{1,0} parameter(1)
      dot.1 = f64[2,2]{1,0} dot(v_0.1, v_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT tuple.1 = (f64[2,2]{1,0}) tuple(dot.1)
    }
    (Tensor ((19 22) (43 50)) (dims (2 2)) (type_ Float))
    |}]
;;

let%expect_test "jit and sum" =
  Staged.unstage
    (jit' ~print_hlo:true ~f:(fun x -> Value.sum x) ())
    (Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ]))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.2, entry_computation_layout={(f64[2,2]{1,0})->(f64[])}

    sum.1 {
      left.1 = f64[] parameter(0)
      right.1 = f64[] parameter(1)
      ROOT add.1 = f64[] add(left.1, right.1)
    }

    ENTRY xla_call.2 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      constant.1 = f64[] constant(0)
      reduce.1 = f64[] reduce(v_0.1, constant.1), dimensions={0,1}, to_apply=sum.1
      ROOT tuple.1 = (f64[]) tuple(reduce.1)
    }
    (Tensor 10 Float)
    |}]
;;

let%expect_test "jit and broadcast" =
  Staged.unstage
    (jit' ~print_hlo:true ~f:(fun x -> Value.broadcast x ~dims:[: 2; 2; 2 :]) ())
    (Value.of_tensor (Tensor.of_list2_exn Float [ [ 1.; 2. ]; [ 3.; 4. ] ]))
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[2,2]{1,0})->(f64[2,2,2]{2,1,0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2,2]{1,0} parameter(0)
      broadcast.1 = f64[2,2,2]{2,1,0} broadcast(v_0.1), dimensions={1,2}
      ROOT tuple.1 = (f64[2,2,2]{2,1,0}) tuple(broadcast.1)
    }
    (Tensor (((1 2) (3 4)) ((1 2) (3 4))) (dims (2 2 2)) (type_ Float))
    |}]
;;

let%expect_test "jit caches the compiled executable per input structure" =
  let jitted = Staged.unstage (jit' ~print_hlo:true ~f:(fun x -> Value.O.(x * x)) ()) in
  (* The first call traces and compiles, printing the HLO. *)
  let a = jitted (Value.of_float 2.) in
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      multiply.1 = f64[] multiply(v_0.1, v_0.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    |}];
  (* A second call with the same input structure reuses the compiled executable - nothing
     is printed. *)
  let b = jitted (Value.of_float 5.) in
  [%expect {| |}];
  (* A different input structure is a separate cache entry, so it compiles again. *)
  let c = jitted (Value.of_tensor (Tensor.of_list Float [ 1.; 2. ])) in
  [%expect
    {|
    HloModule xla_call.1, input_output_alias={ {0}: (0, {}, may-alias) }, entry_computation_layout={(f64[2]{0})->(f64[2]{0})}

    ENTRY xla_call.1 {
      v_0.1 = f64[2]{0} parameter(0)
      multiply.1 = f64[2]{0} multiply(v_0.1, v_0.1)
      ROOT tuple.1 = (f64[2]{0}) tuple(multiply.1)
    }
    |}];
  print_s [%message (a : Value.t) (b : Value.t) (c : Value.t)];
  [%expect
    {|
    ((a (Tensor 4 Float)) (b (Tensor 25 Float))
     (c (Tensor (1 4) (dims (2)) (type_ Float))))
    |}]
;;

let%expect_test "distinct constants are fed as separate runtime parameters" =
  (* [x * 3 + 5] hoists two constants, so the HLO has two const parameters. Each must
     receive its own value: for x = 2 the result is 11, whereas feeding the constants in a
     swapped order ([x * 5 + 3]) would give 13. *)
  Staged.unstage
    (jit'
       ~print_hlo:true
       ~f:(fun x -> Value.O.((x * Value.of_float 3.) + Value.of_float 5.))
       ())
    (Value.of_float 2.)
  |> [%sexp_of: Value.t]
  |> print_s;
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      c_0.1 = f64[] parameter(1)
      multiply.1 = f64[] multiply(v_0.1, c_0.1)
      c_1.1 = f64[] parameter(2)
      add.1 = f64[] add(multiply.1, c_1.1)
      ROOT tuple.1 = (f64[]) tuple(add.1)
    }
    (Tensor 11 Float)
    |}]
;;

let%expect_test "one executable serves a closure whose captured constant changes" =
  let c = ref 3. in
  let jitted =
    Staged.unstage (jit' ~print_hlo:true ~f:(fun x -> Value.O.(x * Value.of_float !c)) ())
  in
  (* The first call compiles (HLO printed), feeding the current constant as a parameter. *)
  let r1 = jitted (Value.of_float 2.) in
  [%expect
    {|
    HloModule xla_call.1, entry_computation_layout={(f64[], f64[])->(f64[])}

    ENTRY xla_call.1 {
      v_0.1 = f64[] parameter(0)
      c_0.1 = f64[] parameter(1)
      multiply.1 = f64[] multiply(v_0.1, c_0.1)
      ROOT tuple.1 = (f64[]) tuple(multiply.1)
    }
    |}];
  (* The captured constant changes, but the structure does not: the executable is reused
     (no HLO) and the new value is fed in - so r1 uses 3 (= 6) and r2 uses 10 (= 20). *)
  c := 10.;
  let r2 = jitted (Value.of_float 2.) in
  [%expect {| |}];
  print_s [%message (r1 : Value.t) (r2 : Value.t)];
  [%expect {| ((r1 (Tensor 6 Float)) (r2 (Tensor 20 Float))) |}]
;;

let%expect_test "a cache hit feeds the call's own (multiple) constants, in order" =
  let c1 = ref 3.
  and c2 = ref 5. in
  let jitted =
    Staged.unstage
      (jit' ~f:(fun x -> Value.O.((x * Value.of_float !c1) + Value.of_float !c2)) ())
  in
  let r1 = jitted (Value.of_float 2.) in
  c1 := 10.;
  c2 := 100.;
  (* The reused executable is fed [c1 = 10], [c2 = 100] in the right slots: 2*10 + 100 =
     120 (a swapped order would give 2*100 + 10 = 210). *)
  let r2 = jitted (Value.of_float 2.) in
  print_s [%message (r1 : Value.t) (r2 : Value.t)];
  [%expect {| ((r1 (Tensor 11 Float)) (r2 (Tensor 120 Float))) |}]
;;
