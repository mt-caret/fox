open! Core
open! Ox_kernel
open! Fox_core

let unary infer = function
  | [: input :] -> infer input
  | operands ->
    Or_error.error_s [%message "Expected one tensor" (operands : Shape.t iarray)]
;;

(* Fox requests a pushforward only when an input is active. Each of these primitives has
   one floating operand and uses Float32 arithmetic in its linearization. *)
let direction tangents = Value.cast (Option.value_exn tangents.:(0)) Float32

let cap_shape ~part limit (input : Shape.t) =
  if (not (Type.Packed.equal input.type_ (T Bfloat16)))
     || not (Float.between limit ~low:0x1p-126 ~high:0x1.fep127)
  then
    Or_error.error_string
      "Fox.soft_cap: expected Bfloat16 logits and a limit in the positive normal \
       Bfloat16 range"
  else (
    match part with
    | `Value -> Ok input
    | `Slope -> Ok { input with type_ = T Float32 })
;;

(* x c / hypot(x,c). A single ratio in [0,1] suffices for both the output and its slope.
   In particular, squaring a large finite Bfloat16 input before dividing would spuriously
   turn the result into zero or NaN. *)
let lower_cap ~part limit (context : Primitive_backend.context) =
  let builder = context.builder in
  let dims = context.shape.dims in
  let value = context.operands.:(0) in
  let module X = Openxla.Op in
  let constant x =
    X.scalar_f32 builder (F32.of_f64 (F64.unbox x))
    |> X.broadcast_in_dim_iarray ~dims ~axes:[::]
  in
  let x = X.convert value F32 in
  let magnitude = X.abs x in
  let limit = constant limit in
  let larger = X.gt magnitude limit in
  let select ~on_true ~on_false = X.select ~mask:larger ~on_true ~on_false in
  let ratio =
    X.div
      (select ~on_true:limit ~on_false:magnitude)
      (select ~on_true:magnitude ~on_false:limit)
  in
  let one = constant 1. in
  let denominator = X.sqrt (X.add one (X.mul ratio ratio)) in
  match part with
  | `Value ->
    let signed =
      X.select ~mask:(X.lt x (constant 0.)) ~on_true:(X.neg limit) ~on_false:limit
    in
    X.convert (X.div (select ~on_true:signed ~on_false:x) denominator) BF16
  | `Slope ->
    let scale = X.div (select ~on_true:ratio ~on_false:one) denominator in
    X.mul (X.mul scale scale) scale
;;

let declare_cap ~name ~part ~jvp =
  Primitive.declare
    ~name
    (module Float)
    ~infer:(fun limit -> unary (cap_shape ~part limit))
    [: Implements (Primitive.eager, fun _ _ -> invalid_arg "Fox.soft_cap: requires jit")
     ; Implements (Primitive_backend.backend, lower_cap ~part)
     ; Primitive.jvp jvp
    :]
;;

let slope_declaration =
  declare_cap
    ~name:"Fox_loss.Sparse.soft_cap_slope"
    ~part:`Slope
    ~jvp:(fun limit ~operands ~primal ~tangents ->
      let dx = direction tangents in
      let x = Value.cast operands.:(0) Float32 in
      let bound = Value.scalar_like x limit |> Value.broadcast ~dims:(Value.dims x) in
      (* The slope is (c / hypot(c, x))^3. Divide both terms by their maximum before
         squaring so that large finite logits stay finite. *)
      let scale = Value.maximum bound (Value.maximum x (Value.neg x)) in
      let a = Value.div x scale in
      let b = Value.div bound scale in
      let denominator = Value.add (Value.mul a a) (Value.mul b b) in
      let factor = Value.div (Value.mul primal a) denominator in
      Value.mul dx (Value.scale (Value.div factor scale) (-3.)))
;;

let slope x ~limit = Primitive.call slope_declaration ~static:limit ~operands:[: x :]

let cap_declaration =
  declare_cap
    ~name:"Fox_loss.Sparse.soft_cap"
    ~part:`Value
    ~jvp:(fun limit ~operands ~primal:_ ~tangents ->
      let dx = direction tangents in
      let weight = slope operands.:(0) ~limit in
      Value.cast (Value.mul weight dx) Bfloat16)
;;

let soft_cap x ~limit = Primitive.call cap_declaration ~static:limit ~operands:[: x :]

let online_shape (input : Shape.t) =
  (* The CUDA grid has one program per row. Its base pointer uses a 64-bit offset. The
     signed 32-bit column loop increments by 4096 on the final iteration, even for a
     partial tile. Check the Float32 byte size too. *)
  let elements =
    Iarray.fold input.dims ~init:1 ~f:(fun n dim ->
      if dim <= 0 || n > Int.max_value / 4 / dim then 0 else n * dim)
  in
  let width = if Iarray.is_empty input.dims then 0 else Iarray.last_exn input.dims in
  if Type.Packed.equal input.type_ (T Bfloat16)
     && elements > 0
     && width > 0
     && width <= 0x7fff_f000
     && elements / width <= 0x7fff_ffff
  then Ok { input with type_ = T Float32 }
  else
    Or_error.error_s
      [%message
        "online_log_softmax: expected a nonempty Bfloat16 tensor with 32-bit row and \
         column counts"
          (input : Shape.t)]
;;

let requires_cuda () = invalid_arg "Fox.online_log_softmax: requires a CUDA jit"

let lower_online () (context : Primitive_backend.context) =
  match context.target with
  | `Cpu | `Plugin _ -> requires_cuda ()
  | `Cuda _ -> Online_log_softmax.lower ?report:context.report context.operands.:(0)
;;

let online_declaration =
  Primitive.declare
    ~name:"Fox_loss.Sparse.online_log_softmax"
    (module Unit)
    ~infer:(fun () -> unary online_shape)
    [: Implements (Primitive.eager, fun () _ -> requires_cuda ())
     ; Implements (Primitive_backend.backend, lower_online)
     ; Primitive.jvp (fun () ~operands:_ ~primal ~tangents ->
         let dx = direction tangents in
         let mean =
           Value.mul (Value.exp primal) dx
           |> Value.sum ~dims:(`Just [ -1 ]) ~keep_dims:true
           |> Value.broadcast ~dims:(Value.dims primal)
         in
         Value.sub dx mean)
    :]
;;

let online_log_softmax input =
  Primitive.call online_declaration ~static:() ~operands:[: input :]
;;

let as_unary declaration op =
  match Op.as_custom op with
  | Some (~primitive, ~operands:[: input :]) ->
    Option.map (Primitive.matches declaration primitive) ~f:(fun static ->
      ~input, ~static)
  | None | Some _ -> None
;;

let as_cap op ~part =
  let declaration =
    match part with
    | `Value -> cap_declaration
    | `Slope -> slope_declaration
  in
  Option.map (as_unary declaration op) ~f:(fun (~input, ~static:limit) -> ~input, ~limit)
;;

let as_online op =
  Option.map (as_unary online_declaration op) ~f:(fun (~input, ~static:()) -> input)
;;
