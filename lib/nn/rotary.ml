open! Core
open! Ox_kernel
open! Fox_core

type t =
  { cos : Value.t [@shape [ time; pairs ]]
  ; sin : Value.t [@shape [ time; pairs ]]
  }
[@@deriving fox]

let of_frequencies ?(offset = 0) ~time frequencies =
  let pairs = Iarray.length frequencies in
  if pairs = 0 || not (Iarray.for_all frequencies ~f:Float32.is_finite)
  then invalid_arg "Fox_nn.Rotary.of_frequencies: expected nonempty finite frequencies";
  if offset < 0 || time < 0 || time > Int.max_value - offset
  then invalid_arg "Fox_nn.Rotary.create: invalid position range";
  let angles =
    Tensor.Typed.F32.init_rows ~rows:time ~columns:pairs ~f:(fun ~row ~column ->
      F32.mul (F32.of_int (offset + row)) (F32.unbox frequencies.:(column)))
  in
  let phase f = Tensor.Typed.F32.map angles ~f |> Value.of_typed_tensor in
  { cos = phase F32.cos; sin = phase F32.sin }
;;

let create ?(theta = 10_000.) ?(offset = 0) ~time ~depth () =
  let theta = Float32.of_float theta in
  if not (Float32.is_finite theta && Float32.(theta > 0.0s))
  then invalid_arg "Fox_nn.Rotary.create: theta must be finite and positive";
  if depth <= 0 || depth % 2 <> 0
  then invalid_arg "Fox_nn.Rotary.create: expected a positive even head depth";
  let pairs = depth / 2 in
  let frequencies =
    Iarray.init pairs ~f:(fun i ->
      let exponent = Float32.of_float (Float.of_int i /. Float.of_int pairs) in
      Float32.div 1.0s (Float32.pow theta exponent))
  in
  of_frequencies ~offset ~time frequencies
;;

let%fox apply
  ~(layout : ([ `Interleaved | `Split_half ][@static]))
  ({ cos; sin } : t)
  (x : (Value.t[@shape prefix @ [ time; 2 * pairs ]]))
  : (Value.t[@shape prefix @ [ time; 2 * pairs ]])
  =
  let dims = Value.dims x in
  let pairs = Iarray.last_exn (Value.dims cos) in
  let ~x, ~cos, ~sin, stride =
    match layout with
    | `Split_half -> ~x, ~cos, ~sin, pairs
    | `Interleaved ->
      let prefix = Iarray.subo dims ~len:(Iarray.length dims - 1) in
      let x = Value.reshape x ~dims:(Iarray.append prefix [: pairs; 2 :]) in
      let column v = Value.reshape v ~dims:(Iarray.append (Value.dims v) [: 1 :]) in
      ~x, ~cos:(column cos), ~sin:(column sin), 1
  in
  let re = Value.slice x ~dim:(-1) ~start:0 ~stop:stride in
  let im = Value.slice x ~dim:(-1) ~start:stride ~stop:(2 * stride) in
  let broadcast = Value.broadcast ~dims:(Value.dims re) in
  let cos = broadcast cos in
  let sin = broadcast sin in
  let left = Value.sub (Value.mul re cos) (Value.mul im sin) in
  let right = Value.add (Value.mul re sin) (Value.mul im cos) in
  Value.concat [ left; right ] ~dim:(-1) |> Value.reshape ~dims
;;

let%fox fused_qkv
  ~(eps : (float[@static]))
  ~(query_scale : (float[@static]))
  ({ cos; sin } : (t[@static]))
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; 3; heads; depth ]])
  =
  Primitive.call
    Qkv_kernel.forward
    ~static:{ eps; query_scale }
    ~operands:[: qkv; cos; sin :]
;;

let%fox apply_at
  ~(layout : ([ `Interleaved | `Split_half ][@static]))
  ({ cos; sin } : t)
  ~(positions : (Value.t[@shape [ steps ]]))
  (x : (Value.t[@shape prefix @ [ steps; 2 * pairs ]]))
  : (Value.t[@shape prefix @ [ steps; 2 * pairs ]])
  =
  let select table = Value.gather table ~dim:0 ~indices:positions in
  (apply ~layout [@fox]) { cos = select cos; sin = select sin } x
;;
