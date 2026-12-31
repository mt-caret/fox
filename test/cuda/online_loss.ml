open! Core
open! Ox
open! Fox_core
module Sparse = Fox_loss.Sparse

let compare_result name ~expected ~actual =
  let as_f32 x =
    eval ~f:(fun () -> Value.cast x Float32) |> Value.to_typed_tensor_exn Float32
  in
  let expected = as_f32 expected in
  let actual = as_f32 actual in
  let dims = Tensor.Typed.dims expected in
  if not ([%equal: int iarray] dims (Tensor.Typed.dims actual))
  then raise_s [%message "Unexpected loss shape" (name : string) (dims : int iarray)];
  Tensor.Typed.iteri expected ~f:(fun index expected ->
    let actual = Tensor.Typed.get actual index in
    if not
         Float32.(
           equal actual expected
           || (is_nan actual && is_nan expected)
           || abs (actual - expected) <= 1e-5s + (1e-5s * abs expected))
    then
      raise_s
        [%message
          "Online cross entropy mismatch"
            (name : string)
            (dims : int iarray)
            (index : int iarray)
            (expected : Float32.t)
            (actual : Float32.t)])
;;

let check_rounded_logits client ~classes =
  (* 1.003 rounds to 1 in Bfloat16. Every class is equally likely, even when the
     classifier computes its logits in Float32 and narrows them inside the jit. *)
  let targets = Value.indices [: 0; 0 :] in
  let logits =
    Tensor.init Float32 ~dims:[: 2; classes :] ~f:(fun _ -> 1.003s) |> Value.of_tensor
  in
  let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    (Sparse.online_cross_entropy () [@fox]) ~targets (Value.cast x Bfloat16)
  in
  let expected = Value.of_float ~type_:Float32 (Float.log (Float.of_int classes)) in
  let actual = Fox.jit ~client ~result:`Host loss logits in
  compare_result "rounding before normalization" ~expected ~actual;
  let ~value, ~gradient =
    Fox.jit ~client ~result:`Host (Fox.grad_and_value loss) logits
  in
  compare_result "rounding with pullback" ~expected ~actual:value;
  let expected =
    let p = 1. /. Float.of_int classes in
    Tensor.init Bfloat16 ~dims:[: 2; classes :] ~f:(fun i ->
      let target = if i.:(1) = 0 then 1. else 0. in
      Bfloat16.of_float ((p -. target) /. 2.))
    |> Value.of_tensor
  in
  compare_result "rounded probabilities in pullback" ~expected ~actual:gradient
;;

let check client ~classes ~targets ~logit =
  let values f =
    Tensor.init
      Bfloat16
      ~dims:[: Iarray.length targets; classes :]
      ~f:(fun index -> Bfloat16.of_float (f ~row:index.:(0) ~col:index.:(1)))
    |> Value.of_tensor
  in
  let logits = values logit in
  let tangents = values (fun ~row ~col -> Float.of_int (((row + col) % 7) - 3)) in
  let targets = Value.indices targets in
  let objective ~online =
    let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      match online with
      | true -> (Sparse.online_cross_entropy ~ignore_index:(-1) () [@fox]) ~targets x
      | false ->
        (Sparse.cross_entropy ~ignore_index:(-1) () [@fox])
          ~targets
          (Value.cast x Float32)
    in
    loss
  in
  let pull ~online =
    let%fox scaled (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      Value.div ((objective ~online [@fox]) x) (Value.of_float ~type_:Float32 40.)
    in
    let run = Fox.jit ~client ~result:`Host (Fox.grad_and_value scaled) in
    run logits
  in
  let ~value, ~gradient = pull ~online:true in
  let ~value:y, ~gradient:g = pull ~online:false in
  compare_result "scaled loss" ~expected:y ~actual:value;
  compare_result "scaled gradient" ~expected:g ~actual:gradient;
  let run ~online =
    let push =
      Fox.jit ~client ~result:`Host (Fox.jvp (Fox.grad_and_value (objective ~online)))
    in
    push logits ~tangents
  in
  let ~value:(~value, ~gradient), ~tangent:(~value:slope, ~gradient:hvp) =
    run ~online:true
  in
  let ~value:(~value:y, ~gradient:g), ~tangent:(~value:dy, ~gradient:dg) =
    run ~online:false
  in
  compare_result "loss" ~expected:y ~actual:value;
  compare_result "gradient" ~expected:g ~actual:gradient;
  compare_result "directional derivative" ~expected:dy ~actual:slope;
  compare_result "Hessian-vector product" ~expected:dg ~actual:hvp
;;

let check_indices client =
  let%fox run
    ~(targets : (Value.t[@shape [ rows ]]))
    (x : (Value.t[@shape [ rows; classes ]]))
    : value:(Value.t[@shape []]) * gradient:(Value.t[@shape [ rows; classes ]])
    =
    let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      (Sparse.online_cross_entropy () [@fox]) ~targets x
    in
    (Fox.grad_and_value loss [@fox]) x
  in
  let run = Fox.jit ~client ~result:`Host run in
  let logits =
    Tensor.Typed.create Bfloat16 ~dims:[: 2; 3 :] (Bfloat16.of_float 0.)
    |> Value.of_typed_tensor
  in
  Device.check_invalid_argument ~message:"Fox: index out of bounds" (fun () ->
    ignore (run ~targets:(Value.indices [: 0; 3 :]) logits));
  let ~value, ~gradient:_ = run ~targets:(Value.indices [: 1; 2 :]) logits in
  compare_result
    "valid loss after invalid labels"
    ~expected:(Value.of_float ~type_:Float32 (Float.log 3.))
    ~actual:value
;;

(* The private matmul result can become the gradient buffer. The same logits passed as a
   function argument have to survive the call. Exercise both sides of a tile boundary and
   the last column in a partial tile. *)
let check_projection client ~soft_cap ~with_bias ~copy =
  let labels = [: 0; 8191; 8192; 16_390 :] in
  let rows = Iarray.length labels in
  let targets = Value.indices labels in
  let identity =
    Tensor.init Bfloat16 ~dims:[: rows; rows :] ~f:(fun i ->
      Bfloat16.of_float (if i.:(0) = i.:(1) then 1. else 0.))
    |> Value.of_tensor
  in
  let weights =
    Tensor.init Bfloat16 ~dims:[: rows; 16_391 :] ~f:(fun i ->
      Bfloat16.of_float
        (if i.:(1) = labels.:(i.:(0)) then 4. else Float.of_int (i.:(1) % 7)))
    |> Value.of_tensor
  in
  let input = Fox_jit.device_put ~client weights in
  let bias =
    Tensor.init Bfloat16 ~dims:[: 16_391 :] ~f:(fun i ->
      Bfloat16.of_float (if i.:(0) % 2 = 0 then 0.25 else -0.5))
    |> Value.of_tensor
  in
  let%fox affine ~(project : (bool[@static])) (x : (Value.t[@shape [ rows; classes ]]))
    : (Value.t[@shape [ rows; classes ]])
    =
    let y = if project then Value.matmul identity x else x in
    if with_bias then Value.add y (Value.broadcast bias ~dims:(Value.dims y)) else y
  in
  let%fox objective (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    match copy with
    | false -> (Sparse.online_cross_entropy ?soft_cap () [@fox]) ~targets x
    | true ->
      (* The posterior reads the last and target columns before the sparse loss overwrites
         its private input. Test both reads in the partial tile. *)
      let limit = Option.value_exn soft_cap in
      let cap column =
        Value.cast (Value.For_backend.soft_cap column ~limit ~part:`Value) Float32
      in
      let raw = Value.stop_gradient x in
      let targets = Value.reshape targets ~dims:[: rows; 1 :] in
      let target = Value.take_along_axis raw ~dim:1 ~indices:targets |> cap in
      let stop = (Value.dims raw).:(1) in
      let gate = Value.slice raw ~dim:1 ~start:(stop - 1) ~stop |> cap in
      let weights = Value.sigmoid (Value.sub gate target) in
      (Sparse.weighted_cross_entropy ~online:true ~soft_cap:limit () [@fox])
        ~targets
        ~weights
        x
  in
  let evaluate ~project =
    let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      (objective [@fox]) ((affine ~project [@fox]) x)
    in
    Fox.jit ~client ~result:`Host (Fox.grad_and_value loss) input
  in
  let ~value, ~gradient = evaluate ~project:true in
  let ~value:y, ~gradient:g = evaluate ~project:false in
  compare_result "projected loss" ~expected:y ~actual:value;
  compare_result "projected gradient" ~expected:g ~actual:gradient;
  if with_bias
  then (
    let%fox retain (x : (Value.t[@shape [ rows; classes ]]))
      : logits:(Value.t[@shape [ rows; classes ]])
        * gradient:(Value.t[@shape [ rows; classes ]])
      =
      let logits = (affine ~project:true [@fox]) x in
      let gradient = (Fox.grad objective [@fox]) logits in
      ~logits, ~gradient
    in
    let ~logits, ~gradient = Fox.jit ~client ~result:`Host retain input in
    let expected = eval ~f:(fun () -> (affine ~project:false [@fox]) weights) in
    compare_result "live logits" ~expected ~actual:logits;
    compare_result "live gradient" ~expected:g ~actual:gradient);
  let%fox layer (x : (Value.t[@shape dims])) : (Value.t[@shape dims]) = Value.sin x in
  let through layer =
    let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
      let logits = Value.matmul identity ((layer [@fox]) x) in
      (objective [@fox]) logits
    in
    Fox.jit ~client ~result:`Host (Fox.grad_and_value loss) input
  in
  let ~value:y, ~gradient:g = through layer in
  let ~value, ~gradient = through (Fox.remat layer) in
  compare_result "projection after checkpoint" ~expected:y ~actual:value;
  compare_result "gradient through checkpoint" ~expected:g ~actual:gradient;
  compare_result "borrowed weights" ~expected:weights ~actual:input;
  Fox_jit.release input
;;

(* At x = ±20 the cap is exactly ±12 and its slope is 0.216. Check the intermediate
   Bfloat16 rounding of the upstream gradient as well. *)
let check_soft_cap client ~ignored =
  let ignore_index = Option.some_if ignored (-1) in
  let logits = [ [ 20.; 0.; -20. ]; [ 1e30; 0.; -1e30 ]; [ Float.nan; 1.; 2. ] ] in
  let inputs =
    (if ignored then logits else List.take logits 2)
    |> List.map ~f:(List.map ~f:Bfloat16.of_float)
    |> Tensor.of_list2_exn Bfloat16
    |> Value.of_tensor
  in
  let targets =
    if ignored then Value.indices [: 1; 1; -1 :] else Value.indices [: 1; 1 :]
  in
  let%fox loss (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    (Sparse.online_cross_entropy ~soft_cap:15. ?ignore_index () [@fox]) ~targets x
  in
  let ~value, ~gradient =
    Fox.jit ~client ~result:`Host (Fox.grad_and_value loss) inputs
  in
  let partition bound = Float.exp bound +. 1. +. Float.exp (-.bound) in
  let expected = (Float.log (partition 12.) +. Float.log (partition 15.)) /. 2. in
  compare_result
    "bounded loss"
    ~expected:(Value.of_float ~type_:Float32 expected)
    ~actual:value;
  let row ~bound ~slope =
    let entry x target slope =
      let dy = ((Float.exp x /. partition bound) -. target) /. 2. in
      let rounded = Bfloat16.to_float (Bfloat16.of_float dy) in
      Bfloat16.of_float (slope *. rounded)
    in
    [ entry bound 0. slope; entry 0. 1. 1.; entry (-.bound) 0. slope ]
  in
  let rows = [ row ~bound:12. ~slope:0.216; row ~bound:15. ~slope:0. ] in
  let rows =
    if ignored then rows @ [ List.init 3 ~f:(fun _ -> Bfloat16.of_float 0.) ] else rows
  in
  let expected = Tensor.of_list2_exn Bfloat16 rows |> Value.of_tensor in
  compare_result "bounded gradient" ~expected ~actual:gradient
;;

let check_weighted client ~classes ~choices =
  (* Repeat the final class, including one row where all but the first label have zero
     weight. Uniform logits give a closed-form loss and pullback. Capture the complete
     label tensor so a small one becomes a literal in the JIT. *)
  let targets =
    Iarray.init (2 * choices) ~f:(fun i -> if i % choices = 0 then 0 else classes - 1)
    |> Tensor.indices
    |> Tensor.reshape ~dims:[: 2; choices :]
    |> Value.of_tensor
  in
  let weights =
    Tensor.init Float32 ~dims:[: 2; choices :] ~f:(fun i ->
      if i.:(0) = 0 then 1.s else if i.:(1) = 0 then 0.5s else 0.s)
    |> Value.of_tensor
  in
  let logits =
    Tensor.init Bfloat16 ~dims:[: 2; classes :] ~f:(fun _ -> Bfloat16.of_float 1.)
    |> Value.of_tensor
  in
  let%fox objective (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    (Sparse.weighted_cross_entropy ~online:true ~soft_cap:15. () [@fox])
      ~targets
      ~weights
      x
  in
  let ~value, ~gradient =
    Fox.jit ~client ~result:`Host (Fox.grad_and_value objective) logits
  in
  let total = Float.of_int choices in
  let n = Float.of_int classes in
  let expected = Value.of_float ~type_:Float32 ((total +. 0.5) *. Float.log n /. 2.) in
  compare_result "weighted loss" ~expected ~actual:value;
  let slope = (15. /. Float.sqrt 226.) ** 3. in
  let expected =
    Tensor.init Bfloat16 ~dims:[: 2; classes :] ~f:(fun i ->
      let mass, first = if i.:(0) = 0 then total, 1. else 0.5, 0.5 in
      let selected =
        (if i.:(1) = 0 then first else 0.)
        +. if i.:(1) = classes - 1 then mass -. first else 0.
      in
      let dy = Bfloat16.of_float (((mass /. n) -. selected) /. 2.) in
      Bfloat16.of_float (Bfloat16.to_float dy *. slope))
    |> Value.of_tensor
  in
  compare_result "weighted gradient" ~expected ~actual:gradient
;;

(* These class offsets place the raw exponential sum outside Float32's range. The
   resulting scores relative to [shift] are 0, -1, ..., -1, 1. The final label is repeated
   to check the fused scatter in the last partial tile. *)
let check_offsets client ~classes ~shift =
  let last = classes - 1 in
  let targets =
    Tensor.of_list2_exn Int64 [ [ 0L; Int64.of_int last; Int64.of_int last ] ]
    |> Value.of_tensor
  in
  let weights = Tensor.of_list2_exn Float32 [ [ 1.s; 1.s; 1.s ] ] |> Value.of_tensor in
  let offsets =
    Tensor.init Float32 ~dims:[: classes :] ~f:(fun i ->
      let delta = if i.:(0) = 0 then -12. else if i.:(0) = last then 13. else -1. in
      Float32.of_float (shift +. delta))
    |> Value.of_tensor
  in
  let logits =
    Tensor.init Bfloat16 ~dims:[: 1; classes :] ~f:(fun i ->
      Bfloat16.of_float (if i.:(1) = 0 then 20. else if i.:(1) = last then -20. else 0.))
    |> Value.of_tensor
  in
  let%fox objective (x : (Value.t[@shape [ rows; classes ]])) : (Value.t[@shape []]) =
    let capped =
      Value.cast (Value.For_backend.soft_cap x ~limit:15. ~part:`Value) Float32
    in
    let adjusted = Value.add capped (Value.broadcast offsets ~dims:(Value.dims x)) in
    (Sparse.weighted_cross_entropy () [@fox]) ~targets ~weights adjusted
  in
  let ~value, ~gradient =
    Fox.jit ~client ~result:`Host (Fox.grad_and_value objective) logits
  in
  let total = 1. +. Float.exp 1. +. (Float.of_int (classes - 2) *. Float.exp (-1.)) in
  let expected = Value.of_float ~type_:Float32 ((3. *. Float.log total) -. 2.) in
  compare_result "offset loss" ~expected ~actual:value;
  let expected =
    Tensor.init Bfloat16 ~dims:[: 1; classes :] ~f:(fun i ->
      let ~score, ~count, ~slope =
        if i.:(1) = 0
        then ~score:0., ~count:1., ~slope:0.216
        else if i.:(1) = last
        then ~score:1., ~count:2., ~slope:0.216
        else ~score:(-1.), ~count:0., ~slope:1.
      in
      let dy = Bfloat16.of_float ((3. *. Float.exp score /. total) -. count) in
      Bfloat16.of_float (slope *. Bfloat16.to_float dy))
    |> Value.of_tensor
  in
  compare_result "offset gradient" ~expected ~actual:gradient
;;

let check_group_offsets client ~classes =
  (* A single shift would underflow one group. A non-power-of-two group size and a
     different winning column in each group also exercise table and label indexing. *)
  let groups = 3 in
  let rows = 5 in
  let data ~dims ~f = Tensor.init Float32 ~dims ~f |> Value.of_tensor in
  let targets =
    Tensor.init Int64 ~dims:[: groups; rows; 3 :] ~f:(fun i ->
      if i.:(2) = 0 then Int64.of_int i.:(1) else Int64.of_int (classes - 1))
    |> Value.of_tensor
  in
  let weights =
    data ~dims:[: groups; rows; 3 :] ~f:(fun i -> if i.:(2) = 0 then 1.s else 0.25s)
  in
  let dims = [: groups; rows; classes :] in
  let logits =
    Tensor.init Bfloat16 ~dims ~f:(fun _ -> Bfloat16.of_float 0.) |> Value.of_tensor
  in
  let winner group = if group = 0 then classes - 1 else group in
  let offsets =
    data ~dims:[: groups; 1; classes :] ~f:(fun i ->
      let group = i.:(0) in
      let shift =
        match group with
        | 0 -> 128.s
        | 1 -> -128.s
        | _ -> 32.s
      in
      if i.:(2) = winner group then Float32.(shift + 4.s) else shift)
  in
  let%fox objective (x : (Value.t[@shape [ groups; rows; classes ]]))
    : (Value.t[@shape []])
    =
    let capped =
      Value.cast (Value.For_backend.soft_cap x ~limit:15. ~part:`Value) Float32
    in
    let adjusted = Value.add capped (Value.broadcast offsets ~dims:(Value.dims x)) in
    (Sparse.weighted_cross_entropy () [@fox]) ~targets ~weights adjusted
  in
  let ~value:loss, ~gradient:pullback =
    Fox.jit ~client ~result:`Host (Fox.grad_and_value objective) logits
  in
  (* The cap has unit slope at zero. Each row selects its own column once and the final
     column twice with weight 0.25. The final column is a winner only in group zero. *)
  let count = Float.of_int (groups * rows) in
  let partition = Float.of_int (classes - 1) +. Float.exp 4. in
  let first_hits = groups - 1 + Bool.to_int (classes = rows) in
  let mass = Float.of_int first_hits +. (0.5 *. Float.of_int rows) in
  let value =
    Value.of_float ~type_:Float32 ((1.5 *. Float.log partition) -. (4. *. mass /. count))
  in
  let gradient =
    Tensor.init Bfloat16 ~dims ~f:(fun i ->
      let column = i.:(2) in
      let p = (if column = winner i.:(0) then Float.exp 4. else 1.) /. partition in
      let first = if column = i.:(1) then 1. else 0. in
      let last = if column = classes - 1 then 0.5 else 0. in
      Bfloat16.of_float (((1.5 *. p) -. first -. last) /. count))
    |> Value.of_tensor
  in
  compare_result "group offset loss" ~expected:value ~actual:loss;
  compare_result "group offset gradient" ~expected:gradient ~actual:pullback
;;

let check_group_projection client ~classes =
  (* A product just past a Bfloat16 boundary, followed by a half-ULP bias. Build the
     reference explicitly so the compiler cannot merge the two roundings. Use different
     biases and offsets per group, and repeat the last label. *)
  let groups = 2 in
  let rows = 3 in
  let dims = [: groups; rows; classes :] in
  let table = [: groups; 1; classes :] in
  let matrix ~dims ~f =
    Tensor.init Bfloat16 ~dims ~f:(fun i -> Bfloat16.of_float (f i)) |> Value.of_tensor
  in
  let scale = 1.03125 in
  let basis =
    matrix ~dims:[: groups; rows; rows :] ~f:(fun i ->
      if i.:(1) = i.:(2) then scale else 0.)
  in
  let input i = 1. +. (Float.of_int ((i.:(1) + i.:(2)) % 4) /. 128.) in
  let bias i = if i.:(0) = 0 then 1. /. 256. else -1. in
  let reference =
    matrix ~dims ~f:(fun i ->
      let product = Bfloat16.to_float (Bfloat16.of_float (scale *. input i)) in
      product +. bias i)
  in
  let offsets =
    Tensor.init Float32 ~dims:table ~f:(fun i ->
      let shift = if i.:(0) = 0 then 128.s else -128.s in
      if i.:(2) = classes - 1 then Float32.(shift + 4.s) else shift)
    |> Value.of_tensor
  in
  let targets =
    Tensor.init Int64 ~dims:[: groups; rows; 3 :] ~f:(fun i ->
      Int64.of_int (if i.:(2) = 0 then 4095 + i.:(1) else classes - 1))
    |> Value.of_tensor
  in
  let%fox evaluate (raw : (Value.t[@shape [ groups; rows; classes ]]))
    : value:(Value.t[@shape []]) * gradient:(Value.t[@shape [ groups; rows; classes ]])
    =
    let cap x =
      Value.cast (Value.For_backend.soft_cap x ~limit:15. ~part:`Value) Float32
    in
    let gate = Value.slice raw ~dim:2 ~start:(classes - 1) ~stop:classes in
    let weights = Value.broadcast (Value.sigmoid (cap gate)) ~dims:(Value.dims targets) in
    let%fox objective (x : (Value.t[@shape [ groups; rows; classes ]]))
      : (Value.t[@shape []])
      =
      let adjusted = Value.add (cap x) (Value.broadcast offsets ~dims) in
      (Sparse.weighted_cross_entropy () [@fox]) ~targets ~weights adjusted
    in
    (Fox.grad_and_value objective [@fox]) raw
  in
  let%fox projected
    ~(bias : (Value.t[@shape [ groups; 1; classes ]]))
    ~(input : (Value.t[@shape [ groups; rows; classes ]]))
    : value:(Value.t[@shape []]) * gradient:(Value.t[@shape [ groups; rows; classes ]])
    =
    let raw = Value.add (Value.matmul basis input) (Value.broadcast bias ~dims) in
    (evaluate [@fox]) raw
  in
  let ~value:loss, ~gradient:pullback =
    Fox.jit
      ~client
      ~result:`Host
      projected
      ~bias:(matrix ~dims:table ~f:bias)
      ~input:(matrix ~dims ~f:input)
  in
  let ~value, ~gradient = Fox.jit ~client ~result:`Host evaluate reference in
  compare_result "rounded grouped loss" ~expected:value ~actual:loss;
  compare_result "rounded grouped gradient" ~expected:gradient ~actual:pullback
;;

let run client =
  check_group_projection client ~classes:6144;
  check_group_projection client ~classes:8192;
  check_group_offsets client ~classes:4099;
  check_group_offsets client ~classes:5;
  check_offsets client ~classes:4099 ~shift:128.;
  check_offsets client ~classes:5 ~shift:(-128.);
  check_weighted client ~classes:1 ~choices:2;
  check_weighted client ~classes:4099 ~choices:3;
  check_weighted client ~classes:5 ~choices:4;
  check_soft_cap client ~ignored:false;
  check_soft_cap client ~ignored:true;
  check_projection client ~soft_cap:None ~with_bias:false ~copy:false;
  check_projection client ~soft_cap:(Some 15.) ~with_bias:false ~copy:false;
  check_projection client ~soft_cap:(Some 15.) ~with_bias:true ~copy:false;
  check_projection client ~soft_cap:(Some 15.) ~with_bias:true ~copy:true;
  check_indices client;
  check_rounded_logits client ~classes:1;
  check_rounded_logits client ~classes:2;
  let tied ~row:_ ~col:_ = 1e30 in
  check client ~classes:1 ~targets:[: 0 :] ~logit:tied;
  check client ~classes:3 ~targets:[: 2; -1; 0 :] ~logit:tied;
  check client ~classes:65 ~targets:[: -1; -1 :] ~logit:tied;
  check client ~classes:3 ~targets:[: -1; -1; -1; 1 :] ~logit:(fun ~row ~col ->
    match row, col with
    | 0, 0 -> Float.nan
    | 1, 1 -> Float.infinity
    | 2, _ -> Float.neg_infinity
    | _ -> 0.);
  check client ~classes:7 ~targets:[: 1; 0; 2 :] ~logit:(fun ~row ~col ->
    match row, col with
    | 0, 0 -> Float.infinity
    | 1, _ -> Float.neg_infinity
    | 2, 3 -> Float.nan
    | _ -> 0.);
  (* The maximum first appears in the last partial tile. A tile of negative infinities
     before it must not poison a row with a finite normalizer. *)
  check client ~classes:8195 ~targets:[: 8194; 4097 :] ~logit:(fun ~row ~col ->
    if row = 0 && col < 4096
    then Float.neg_infinity
    else if col >= 8192
    then 9.
    else Float.of_int (col % 5));
  check client ~classes:50304 ~targets:[: 50256; 0 :] ~logit:(fun ~row ~col ->
    Float.of_int ((row + col) % 11) -. 5.)
;;
