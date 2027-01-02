open! Core
open! Fox_core
open! Expect_test_helpers_core
module Optim = Fox_optim.Make (Value.Tuple2)

let pair x y = Value.of_float x, Value.of_float y

let show (x, y) =
  let round x = Float.round_decimal ~decimal_digits:11 (Value.to_float_exn x) in
  print_s [%sexp ((round x, round y) : float * float)]
;;

let%expect_test "global clipping uses every leaf and survives large gradients" =
  let run = Fox.jit ~result:`Host (Optim.clip_by_global_norm ~max_norm:1.) in
  List.iter [ 1.; 1e200 ] ~f:(fun scale ->
    let g = pair (3. *. scale) (4. *. scale) in
    show (run g);
    [%expect {| (0.6 0.8) |}]);
  show (run (pair 0. 0.));
  [%expect {| (0 0) |}];
  show (run (pair 0.1 (-0.2)));
  [%expect {| (0.1 -0.2) |}]
;;

let%expect_test "SGD, Adam and decoupled decay" =
  let weights = pair 2. (-3.) in
  let gradients = pair 1. (-1.) in
  let state = Optim.init weights in
  let learning_rate = Value.of_float 0.1 in
  let corrections = Optim.corrections ~step:1 () in
  eval ~f:(fun () ->
    show ((Optim.sgd [@fox]) ~learning_rate ~gradients weights);
    [%expect {| (1.9 -2.9) |}];
    let ~params:updated, ~first_moment:m, ~second_moment:v =
      (Optim.adam ~eps:1. () [@fox]) ~learning_rate ~gradients ~corrections state
    in
    show updated;
    show m;
    show v);
  [%expect {|
    (1.95 -2.95)
    (0.1 -0.1)
    (0.001 0.001)
    |}];
  let update = Fox.jit ~result:`Host (Optim.adamw ~eps:1. ~weight_decay:0.5 ()) in
  let ~params:decayed, .. = update ~learning_rate ~gradients ~corrections state in
  show decayed;
  [%expect {| (1.85 -2.8) |}]
;;

let%expect_test "cosine decay reaches both endpoints and then stays constant" =
  let rate step =
    Fox_optim.cosine_decay ~steps:5 ~warmup_steps:2 ~peak:1. ~final:0. ~step
  in
  print_s [%sexp (List.map [ 0; 1; 2; 3; 4; 10 ] ~f:rate : float list)];
  [%expect {| (0.5 1 1 0.5 0 0) |}];
  require_does_raise (fun () -> rate (-1));
  [%expect {| (Invalid_argument "Fox_optim.cosine_decay: invalid step count") |}];
  require_does_raise (fun () -> Optim.corrections ~step:0 ());
  [%expect {| (Invalid_argument "Fox_optim.corrections: steps start at one") |}]
;;

let f32 x = Value.of_float ~type_:Float32 x

let%expect_test "a non-finite gradient makes every clipped leaf NaN" =
  let clip = Optim.clip_by_global_norm ~max_norm:1. in
  let run = Fox.jit ~result:`Host clip in
  (* The sign of a NaN can differ across backends. *)
  let value x =
    let x = Value.to_float32_exn x in
    if Float32.is_nan x then Float32.nan else x
  in
  let values (x, y) = [ value x; value y ] in
  let show ~left ~right =
    let gradients = f32 left, f32 right in
    let eager = eval ~f:(fun () -> (clip [@fox]) gradients) in
    let jit = run gradients in
    print_s
      [%message
        "" ~eager:(values eager : Float32.t list) ~jit:(values jit : Float32.t list)]
  in
  List.iter [ Float.nan; Float.infinity; Float.neg_infinity ] ~f:(fun bad ->
    show ~left:bad ~right:100.;
    [%expect {|
      ((eager (NAN NAN))
       (jit   (NAN NAN)))
      |}];
    show ~left:100. ~right:bad;
    [%expect {|
      ((eager (NAN NAN))
       (jit   (NAN NAN)))
      |}])
;;

let%expect_test "clipping at the limit preserves small components" =
  let clip = Optim.clip_by_global_norm ~max_norm:1e30 in
  let gradients = f32 1e30, f32 1e-20 in
  let small (_, small) = Value.to_float32_exn small in
  let before = small gradients in
  let eager = eval ~f:(fun () -> (clip [@fox]) gradients) |> small in
  let jit = Fox.jit ~result:`Host clip gradients |> small in
  print_s [%message (before : Float32.t) (eager : Float32.t) (jit : Float32.t)];
  [%expect
    {|
    ((before 9.99999968E-21)
     (eager  9.99999968E-21)
     (jit    9.99999968E-21))
    |}]
;;

let%expect_test "Float32 clipping keeps a representable result even if the ratio \
                 underflows"
  =
  List.iter [ 1.; 1e-7 ] ~f:(fun max_norm ->
    let clip = Optim.clip_by_global_norm ~max_norm in
    let g = f32 3e38, f32 (-3e38) in
    let check (x, y) =
      let expected = max_norm /. Float.sqrt 2. in
      let close v target = Float.(abs ((Value.to_float_exn v / target) - 1.) < 1e-6) in
      require (close x expected && close y (-.expected))
    in
    eval ~f:(fun () -> check ((clip [@fox]) g));
    check (Fox.jit ~result:`Host clip g));
  List.iter [ 1e-46; 1e39 ] ~f:(fun max_norm ->
    require_does_raise (fun () ->
      eval ~f:(fun () -> (Optim.clip_by_global_norm ~max_norm [@fox]) (f32 0., f32 0.)));
    [%expect
      {|
      (Invalid_argument
       "Fox_optim: expected positive finite max_norm in parameter precision")
      |}])
;;

let%test_unit "global clipping agrees with a Float64 norm across Float32 exponents" =
  let open Base_quickcheck in
  let max_norm = 0x1p-24 in
  let clip = Optim.clip_by_global_norm ~max_norm in
  let run = Fox.jit ~result:`Host clip in
  let coordinate =
    let open Generator.Let_syntax in
    let wide =
      let%map exponent = Generator.int_inclusive (-126) 127
      and mantissa = Generator.of_list [ -1.5; -1.; 1.; 1.5 ] in
      Float.ldexp mantissa exponent
    in
    let near_limit =
      let%map n = Generator.int_inclusive (-4) 4 in
      Float.of_int n *. max_norm /. 4.
    in
    Generator.weighted_union
      [ 2., wide
      ; 2., near_limit
      ; ( 1.
        , Generator.of_list
            [ Float.nan; Float.infinity; Float.neg_infinity; 3e38; -3e38; 0. ] )
      ]
    |> Generator.map ~f:Float32.of_float
  in
  (* Keep both leaf shapes fixed so shrinking can isolate a bad coordinate while
     exercising the same compiled program. *)
  let shrinker =
    Shrinker.create (fun xs ->
      List.filter_mapi xs ~f:(fun i x ->
        if Float32.equal x 0.s
        then None
        else Some (List.mapi xs ~f:(fun j y -> if i = j then 0.s else y)))
      |> Sequence.of_list)
  in
  Quickcheck.test
    (Generator.list_with_length coordinate ~length:5)
    ~seed:(`Deterministic "fox-global-clipping")
    ~trials:128
    ~shrinker
    ~sexp_of:[%sexp_of: Float32.t list]
    ~f:(fun xs ->
      let #(left, right) = List.split_n xs 2 in
      let leaf xs = Tensor.of_list Float32 xs |> Value.of_tensor in
      let gradients = leaf left, leaf right in
      (* Every finite Float32 square fits in Float64, even when the Float32 scale factor
         would underflow. Any nonfinite input poisons the whole update. *)
      let xs = List.map xs ~f:Float32.to_float in
      let norm = Float.sqrt (List.sum (module Float) xs ~f:(fun x -> x *. x)) in
      let factor =
        if not (Float.is_finite norm)
        then Float.nan
        else if Float.(norm > max_norm)
        then max_norm /. norm
        else 1.
      in
      let expected = List.map xs ~f:(fun x -> x *. factor) in
      let values leaf =
        let tensor = Value.to_tensor_exn leaf in
        List.init (Tensor.length tensor) ~f:(fun i ->
          Tensor.get_exn Float32 tensor [: i :] |> Float32.to_float)
      in
      let check ~backend (left, right) =
        let actual = values left @ values right in
        let tolerance = 2e-6 *. Float.min max_norm norm in
        let agrees =
          List.for_all2_exn actual expected ~f:(fun actual expected ->
            if Float.is_nan expected
            then Float.is_nan actual
            else Float.(abs (actual - expected) <= tolerance))
        in
        if not agrees
        then
          raise_s
            [%message
              "incorrect global clipping"
                (backend : string)
                (expected : float list)
                (actual : float list)]
      in
      check ~backend:"eager" (eval ~f:(fun () -> (clip [@fox]) gradients));
      check ~backend:"jit" (run gradients))
;;

let%expect_test "AdamW carries moments and corrects their bias across steps" =
  let update = Fox.jit ~result:`Host (Optim.adamw ~weight_decay:0.5 ()) in
  let initial = Optim.init (f32 2., f32 (-3.)) in
  List.foldi
    [ 1., -1.; -0.5, 2.; 0.25, 0.5 ]
    ~init:initial
    ~f:(fun i state (x, y) ->
      let state =
        update
          ~learning_rate:(f32 0.1)
          ~gradients:(f32 x, f32 y)
          ~corrections:(Optim.corrections ~type_:Float32 ~step:(i + 1) ())
          state
      in
      let x, y = Optim.State.params state in
      printf "%.4f %.4f\n" (Value.to_float_exn x) (Value.to_float_exn y);
      state)
  |> ignore;
  [%expect {|
    1.8000 -2.7500
    1.6834 -2.6491
    1.5652 -2.5582
    |}]
;;

let%expect_test "custom Adam coefficients also determine the bias correction" =
  let module Custom =
    Fox_optim.Make_with_betas
      (Value.Tuple2)
      (struct
        let beta1 = 0.5
        let beta2 = 0.75
      end)
  in
  let state = Custom.init (pair 2. (-3.)) in
  let update = Fox.jit ~result:`Host (Custom.adam ~eps:1. ()) in
  update
    ~learning_rate:(Value.of_float 0.1)
    ~gradients:(pair 1. (-1.))
    ~corrections:(Custom.corrections ~step:1 ())
    state
  |> Custom.State.params
  |> show;
  [%expect {| (1.95 -2.95) |}]
;;

let%expect_test "an AdamW update below bfloat16 resolution survives in the master weights"
  =
  require_does_raise (fun () -> Optim.corrections ~type_:Bfloat16 ~step:1 ());
  [%expect {| (Invalid_argument "Fox_optim.corrections: expected Float or Float32") |}];
  let module Optim = Fox_optim.Make (Value) in
  let initial = Value.of_tensor (Tensor.of_list Float32 [ 1.s ]) in
  let learning_rate = Value.of_float32 0.0001s in
  let corrections = Optim.corrections ~type_:Float32 ~step:1 () in
  let update state =
    let weights = Optim.State.params state in
    let gradients =
      grad' ~x:weights ~f:(fun x ->
        let x = Value.cast x Bfloat16 in
        Value.matmul ~out_type:(T Float32) x x)
    in
    (Optim.adamw ~weight_decay:0. () [@fox]) ~learning_rate ~gradients ~corrections state
  in
  let run =
    Staged.unstage
      (Fox_jit.jit (module Optim.State) (module Optim.State) ~result:`Host ~f:update ())
  in
  let ~params:weights, ~first_moment:m, ~second_moment:v = run (Optim.init initial) in
  print_s [%sexp (List.map [ weights; m; v ] ~f:Value.type_ : Type.Packed.t list)];
  [%expect {| (Float32 Float32 Float32) |}];
  let weight = Tensor.Typed.get (Value.to_typed_tensor_exn Float32 weights) [: 0 :] in
  let rounded = Bfloat16.of_float32 weight in
  print_s [%message (weight : Float32.t) (rounded : Bfloat16.t)];
  [%expect {|
    ((weight  0.999899983)
     (rounded 1))
    |}]
;;

let%expect_test "AdamW can decay matrices while leaving normalization gains alone" =
  let gain = Tensor.of_list Float [ 2.; 3. ] |> Value.of_tensor in
  let matrix = Value.of_tensor (Tensor.of_list2_exn Float [ [ 4.; 6. ] ]) in
  let ~first_moment:gradients, .. = Optim.init (gain, matrix) in
  let decay_if (shape : Shape.t) = Iarray.length shape.dims >= 2 in
  let update = Fox.jit ~result:`Host (Optim.adamw ~decay_if ~weight_decay:0.5 ()) in
  let ~params:(gain, matrix), .. =
    update
      ~learning_rate:(Value.of_float 0.25)
      ~corrections:(Optim.corrections ~step:1 ())
      ~gradients
      (Optim.init (gain, matrix))
  in
  print_s [%message (gain : Value.t) (matrix : Value.t)];
  [%expect
    {|
    ((gain (Tensor (2 3) (dims (2)) (type_ Float)))
     (matrix (Tensor ((3.5 5.25)) (dims (1 2)) (type_ Float))))
    |}]
;;
