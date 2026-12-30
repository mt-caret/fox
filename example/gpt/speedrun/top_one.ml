open! Core
open! Ox
open! Fox_core

let%fox route (logits : (Value.t[@shape [ batch; time; experts ]]))
  : weights:(Value.t[@shape [ batch; time; 1 ]])
    * indices:(Value.t[@shape [ batch; time; 1 ]])
    * balance:(Value.t[@shape []])
  =
  let dims = Value.dims logits in
  let experts = dims.:(2) in
  let probabilities = Value.softmax ~dim:2 (Value.cast logits Float32) in
  let indices = Value.argmax probabilities ~dim:2 ~keep_dims:true in
  let weights = Value.take_along_axis probabilities ~dim:2 ~indices in
  (* [counts] is discrete. Only the mean probabilities carry a balancing gradient.
     Reducing a small width avoids atomic updates to a handful of hot counters. *)
  let ids = Value.indices (Iarray.init experts ~f:Fn.id) in
  let assignments =
    Value.eq (Value.broadcast ids ~dims) (Value.broadcast indices ~dims)
    |> fun x -> Value.cast x Float32
  in
  let fractions x = Value.mean x ~dims:(`Just [ 0; 1 ]) in
  let balance =
    Value.mul (fractions assignments) (fractions probabilities)
    |> Value.sum
    |> fun x -> Value.scale x (Float.of_int experts)
  in
  ~weights, ~indices, ~balance
;;

let%fox apply
  ~(ragged : (bool[@static]))
  ~(router : (Value.t[@shape [ experts; width ]]))
  ~(up : (Value.t[@shape [ experts; hidden; width ]]))
  ~(down : (Value.t[@shape [ experts; hidden; width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : delta:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
  =
  let experts = (Value.dims router).:(0) in
  let round y =
    match Value.type_ x with
    | T Bfloat16 -> Value.cast y Bfloat16
    | T Float32 -> y
    | _ -> invalid_arg "Expected a Float32 or Bfloat16 activation"
  in
  let logits =
    (Fox_nn.linear ~precision:`Highest () [@fox])
      ~weight:(Value.transpose (round router))
      x
  in
  let ~weights, ~indices, ~balance = (route [@fox]) logits in
  let ~blocks, ~expert_ids, ~order =
    (Fox_nn.Moe.dispatch ~experts ~block_size:1 [@fox]) ~indices x
  in
  let linear =
    match ragged with
    | true -> Fox_nn.Moe.ragged_linear
    | false -> Fox_nn.Moe.linear
  in
  let project = (linear [@fox]) ~expert_ids in
  let h = project ~weight:(Value.transpose (round up)) blocks |> (Fox_nn.relu [@fox]) in
  let out = project ~weight:(round down) (Value.mul h h) in
  let delta = (Fox_nn.Moe.combine [@fox]) ~weights:(round weights) ~order out in
  ~delta, ~balance
;;

let fixture dims xs = Tensor.of_list Float32 xs |> Tensor.reshape ~dims |> Value.of_tensor

let agrees ~eager ~compiled =
  Tensor.allclose (Value.to_tensor_exn eager) (Value.to_tensor_exn compiled)
;;

let%expect_test "soft gates retain their mass and a tie picks the first expert" =
  let z = Float32.of_float (Float.log 3.) in
  let x = fixture [: 1; 3; 2 :] [ z; 0.s; 0.s; z; 0.s; 0.s ] in
  let ~weights, ~indices, ~balance = Fox.jit ~result:`Host route x in
  print_s [%message (weights : Value.t) (indices : Value.t) (balance : Value.t)];
  [%expect
    {|
    ((weights
      (Tensor (((0.75000006) (0.75000006) (0.5))) (dims (1 3 1)) (type_ Float32)))
     (indices (Tensor (((0) (1) (0))) (dims (1 3 1)) (type_ Int64)))
     (balance (Tensor 1 Float32)))
    |}];
  let%fox loss (x : (Value.t[@shape [ batch; time; experts ]])) : (Value.t[@shape []]) =
    let ~weights, ~indices:_, ~balance = (route [@fox]) x in
    Value.add (Value.sum weights) balance
  in
  let gradient = Fox.jit ~result:`Host (Fox.grad loss) x in
  print_s [%sexp (gradient : Value.t)];
  [%expect
    {|
    (Tensor
     (((0.229166597 -0.229166687) (-0.145833343 0.145833299)
       (0.305555552 -0.305555552)))
     (dims (1 3 2)) (type_ Float32))
    |}];
  let eager = eval ~f:(fun () -> (Fox.grad loss [@fox]) x) in
  print_s [%message (agrees ~eager ~compiled:gradient : bool)];
  [%expect {| ("agrees ~eager ~compiled:gradient" true) |}]
;;

let%expect_test "changing the last token can change training balance while keeping the \
                 earlier outputs fixed"
  =
  let z = Float32.of_float (Float.log 3.) in
  let router = fixture [: 2; 2 :] [ z; 0.s; 0.s; z ] in
  let up = fixture [: 2; 1; 2 :] [ 1.s; 1.s; 1.s; 1.s ] in
  let down = fixture [: 2; 1; 2 :] [ 1.s; 2.s; 3.s; 4.s ] in
  let f = Fox.jit ~result:`Host (apply ~ragged:false) in
  let show ~a ~b =
    let x = fixture [: 1; 3; 2 :] [ 1.s; 0.s; 0.s; 1.s; a; b ] in
    let ~delta, ~balance = f ~router ~up ~down x in
    let ~delta:output, ~balance:auxiliary =
      eval ~f:(fun () -> (apply ~ragged:false [@fox]) ~router ~up ~down x)
    in
    let eager_matches =
      agrees ~eager:output ~compiled:delta && agrees ~eager:auxiliary ~compiled:balance
    in
    print_s [%message (delta : Value.t) (balance : Value.t) (eager_matches : bool)]
  in
  show ~a:2.s ~b:0.s;
  [%expect
    {|
    ((delta
      (Tensor
       (((0.75000006 1.50000012) (2.25000024 3.00000024) (3.5999999 7.19999981)))
       (dims (1 3 2)) (type_ Float32)))
     (balance (Tensor 1.08888888 Float32)) (eager_matches true))
    |}];
  show ~a:0.s ~b:1.s;
  [%expect
    {|
    ((delta
      (Tensor
       (((0.75000006 1.50000012) (2.25000024 3.00000024) (2.25000024 3.00000024)))
       (dims (1 3 2)) (type_ Float32)))
     (balance (Tensor 1.05555558 Float32)) (eager_matches true))
    |}]
;;
