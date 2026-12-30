open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module Shape = Openxla.Shape

let source template ~name ~width ~height ~eps ~skip ~bf16 ~center =
  let f32 x = Printf.sprintf "%.9e" (Float32.to_float (Float32.of_float x)) in
  (* The normalization itself uses Float32 for both input formats. Round dx before adding
     an existing residual derivative, as with an explicit cast. *)
  let ~dtype, ~raw, ~extend, ~narrow, ~delta =
    match bf16 with
    | false -> ~dtype:"f32", ~raw:"%x", ~extend:"", ~narrow:"", ~delta:"%dx"
    | true ->
      ( ~dtype:"bf16"
      , ~raw:"%bits"
      , ~extend:"%x = arith.extf %bits : !input_tile to !tile"
      , ~narrow:"%rounded = arith.truncf %dx : !tile to !input_tile"
      , ~delta:"%rounded" )
  in
  let bindings =
    [ "$NAME", name
    ; "$LOAD", Layer_norm_sources.load
    ; "$TYPE", dtype
    ; "$RAW", raw
    ; "$EXTEND", extend
    ; "$NARROW", narrow
    ; "$DELTA", delta
    ; "$R", Int.to_string height
    ; "$W", Int.to_string width
    ; "$SCALE", f32 (1. /. Float.of_int width)
    ; "$EPS", f32 eps
    ; "$SKIP", Bool.to_string skip
    ; "$CENTER", Bool.to_string center
    ; "$C", Int.to_string (Int.ceil_pow2 width)
    ]
  in
  List.fold
    bindings
    ~init:(Layer_norm_sources.types ^ template)
    ~f:(fun ir (pattern, with_) -> String.substr_replace_all ir ~pattern ~with_)
;;

(* Forward mode can use ordinary XLA operations. Its transpose is implemented by the
   backward kernel below. *)
let tangent builder ~center ~input ~weight ~mean ~stdev ~dx ~dw ~rows ~width =
  let dims = [: rows; width :] in
  let expand v ~axis = X.broadcast_in_dim_iarray v ~dims ~axes:[: axis :] in
  let scale =
    X.scalar_f32 builder (F32.unbox (Float32.of_float (1. /. Float.of_int width)))
    |> X.broadcast_in_dim_iarray ~dims:[: rows :] ~axes:[::]
  in
  let avg x =
    X.reduce_sum_iarray x ~axes:[: 1 :] ~keep_dims:false |> X.mul scale |> expand ~axis:0
  in
  let input = X.convert input F32 in
  let dx = X.convert dx F32 in
  let stdev = expand stdev ~axis:0 in
  let z = X.div (X.sub (X.reshape_iarray input dims) (expand mean ~axis:0)) stdev in
  let dx = X.reshape_iarray dx dims in
  let dc =
    match center with
    | true -> X.sub dx (avg dx)
    | false -> dx
  in
  let dz = X.div (X.sub dc (X.mul z (avg (X.mul z dc)))) stdev in
  let result = X.add (X.mul dz (expand weight ~axis:1)) (X.mul z (expand dw ~axis:1)) in
  X.reshape_iarray (X.convert result BF16) (Shape.dims_iarray (X.shape input))
;;

let lower builder input ~kind ~weight ~eps ~(pass : X.t Operators_intf.Layer_norm.pass) =
  let center =
    match (kind : Operators_intf.Layer_norm.kind) with
    | Layer -> true
    | Rms -> false
  in
  let shape = X.shape input in
  let bf16 =
    match Shape.element_type shape with
    | BF16 -> true
    | _ -> false
  in
  let dims = Shape.dims_iarray shape in
  let width = Iarray.last_exn dims in
  let rows = Shape.num_elements shape / width in
  (* Each warp owns two complete rows. For RMSNorm, grouping four warps per program also
     reduces the number of partial gain gradients by a factor of four. Smaller tiles
     handle row counts that do not divide evenly. *)
  let ~height, ~num_warps =
    match kind with
    | Rms when rows % 8 = 0 -> ~height:8, ~num_warps:4
    | Layer | Rms -> ~height:(if rows % 2 = 0 then 2 else 1), ~num_warps:1
  in
  let call ~suffix ~template ~skip ~results operands =
    let name = [%string "%{Operators_intf.Layer_norm.name kind}_%{suffix}"] in
    X.unsafe_triton_call
      ~name
      ~ir:(source template ~name ~width ~height ~eps ~skip ~bf16 ~center)
      ~grid:(~x:(rows / height), ~y:1, ~z:1)
      ~num_warps
      ~num_stages:1
      ~results
      operands
  in
  (* The pure calls for the primal and gradients share the same inputs. XLA eliminates
     duplicates while respecting explicit checkpoint barriers. *)
  let ~output, ~mean, ~stdev =
    let stat = Shape.create_iarray F32 [: rows :] in
    match
      call
        ~suffix:"forward"
        ~template:Layer_norm_sources.forward
        ~skip:false
        ~results:[: Shape.create_iarray BF16 dims; stat; stat :]
        [: input; weight :]
    with
    | [: output; mean; stdev :] -> ~output, ~mean, ~stdev
    | _ -> assert false
  in
  match pass with
  | Forward -> output
  | Tangent { input = dx; weight = dw } ->
    tangent builder ~center ~input ~weight ~mean ~stdev ~dx ~dw ~rows ~width
  | Backward { cotangent; skip; wrt } ->
    let partial = Shape.create_iarray F32 [: rows / height; width :] in
    (* Without a residual the skip load is statically masked off. Reuse an existing
       pointer instead of materializing a full tensor of zeros. *)
    let residual = Option.value skip ~default:input in
    (match
       call
         ~suffix:"backward"
         ~template:Layer_norm_sources.backward
         ~skip:(Option.is_some skip)
         ~results:[: shape; partial :]
         [: input; weight; cotangent; mean; stdev; residual :]
     with
     | [: dx; partial_dw :] ->
       (match wrt with
        | `Input -> dx
        | `Weight -> X.reduce_sum_iarray partial_dw ~axes:[: 0 :] ~keep_dims:false)
     | _ -> assert false)
;;
