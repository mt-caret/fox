open! Core
open! Fox_core

let check value ~expected =
  let actual = Value.to_tensor_exn value in
  if not (Tensor.allclose expected actual)
  then raise_s [%message "CUDA result mismatch" (expected : Tensor.t) (actual : Tensor.t)]
;;

let check_row_orders client =
  let%fox scatter
    ~(batched : (bool[@static]))
    ~(size : (int[@static]))
    ~(keys : (Value.t[@shape [ 6 ]]))
    (rows : (Value.t[@shape [ 2; 3; width ]]))
    : (Value.t[@shape [ size; width ]])
    =
    let dims = [: 2; 3 :] in
    let indices =
      match batched with
      | true -> Value.reshape keys ~dims |> Value.argsort ~dim:1
      | false -> Value.argsort keys ~dim:0 |> Value.reshape ~dims
    in
    Value.scatter_add rows ~dim:0 ~indices ~size
  in
  let rows =
    Tensor.init Float32 ~dims:[: 2; 3; 256 :] ~f:(fun i ->
      Float32.of_int ((i.:(0) * 768) + (i.:(1) * 256) + i.:(2)))
    |> Value.of_tensor
  in
  let run ~batched ~size =
    let f = scatter ~batched ~size in
    let compiled = Fox.jit ~client ~result:`Host f in
    List.iter
      [ [: 2; 0; 2; 1; 3; 0 :]; [: 4; 4; 4; 4; 4; 4 :] ]
      ~f:(fun keys ->
        let keys = Value.indices keys in
        let expected = eval ~f:(fun () -> (f [@fox]) ~keys rows) |> Value.to_tensor_exn in
        check (compiled ~keys rows) ~expected)
  in
  run ~batched:false ~size:6;
  (* An extra output row must stay zero. Sorting per batch repeats destinations. *)
  run ~batched:false ~size:7;
  run ~batched:true ~size:6;
  (* The reverse permutation equals its own argsort. Compare against raw CUDA scatter
     bitwise because allclose misses zero signs and tiny updates. *)
  let%fox compare_paths
    ~(indices : (Value.t[@shape [ 6 ]]))
    (rows : (Value.t[@shape [ 6; width ]]))
    : sorted:(Value.t[@shape [ 6; width ]]) * raw:(Value.t[@shape [ 6; width ]])
    =
    let restore indices =
      let result = Value.scatter_add rows ~dim:0 ~indices ~size:6 in
      Value.cast result Float
    in
    ~sorted:(restore (Value.argsort indices ~dim:0)), ~raw:(restore indices)
  in
  let compare_paths = Fox.jit ~client ~result:`Host compare_paths in
  let indices = Value.indices [: 5; 4; 3; 2; 1; 0 :] in
  let cases = [: -0.; 0x1p-1074; 0x1p-130; -0x1p-130; 0x1p-126; Float.infinity :] in
  let rows =
    Tensor.init Float ~dims:[: 6; 256 :] ~f:(fun i -> cases.:(i.:(0))) |> Value.of_tensor
  in
  let bits value row =
    Tensor.get_exn Float (Value.to_tensor_exn value) [: row; 0 :] |> Int64.bits_of_float
  in
  List.iter [ Type.Packed.T Float; T Float32; T Bfloat16 ] ~f:(fun (T type_) ->
    let rows = eval ~f:(fun () -> Value.cast rows type_) in
    let ~sorted, ~raw = compare_paths ~indices rows in
    Iarray.iteri cases ~f:(fun row _ ->
      if not (Int64.equal (bits sorted row) (bits raw row))
      then
        raise_s
          [%message "CUDA row restoration changed bits" (type_ : _ Type.t) (row : int)]))
;;

let check_fp8 client ~name ~round:quantize ~midpoint =
  let%fox round (x : (Value.t[@shape [ elements ]])) : (Value.t[@shape [ elements ]]) =
    quantize x
  in
  let round = Fox.jit ~client ~result:`Host round in
  let all =
    Tensor.init Float32 ~dims:[: 65536 :] ~f:(fun i ->
      Bfloat16.of_bits_exn i.:(0) |> Bfloat16.to_float32)
    |> Value.of_tensor
  in
  let run x =
    let expected = eval ~f:(fun () -> quantize x) |> Value.to_tensor_exn in
    let actual = round x |> Value.to_tensor_exn in
    let expected = Tensor.to_typed_exn Float32 expected in
    let actual = Tensor.to_typed_exn Float32 actual in
    Tensor.Typed.iteri expected ~f:(fun index value ->
      let got = Tensor.Typed.get actual index in
      if not (Float32.equal value got || (Float32.is_nan value && Float32.is_nan got))
      then
        raise_s
          [%message
            "CUDA FP8 mismatch"
              (name : string)
              (index : int iarray)
              (value : Float32.t)
              (got : Float32.t)])
  in
  run all;
  let ulp = 0x1p-23 in
  Tensor.of_list
    Float32
    (List.map [ midpoint -. ulp; midpoint; midpoint +. ulp ] ~f:Float32.of_float)
  |> Value.of_tensor
  |> run
;;

let check_fp8_projection client =
  let layer =
    Fox_nn.fp8_linear
      ~input_scale:8.
      ~weight_scale:16.
      ~gradient_scale:8.
      ~gradient_format:`E5m2
      ()
  in
  let%fox project
    ~(weight : (Value.t[@shape [ width; outputs ]]))
    (x : (Value.t[@shape [ rows; width ]]))
    : (Value.t[@shape [ rows; outputs ]])
    =
    (layer [@fox]) ~weight ?bias:None x
  in
  let matrix f =
    Tensor.init Bfloat16 ~dims:[: 16; 16 :] ~f:(fun i -> Bfloat16.of_float (f i))
  in
  let identity = matrix (fun i -> if i.:(0) = i.:(1) then 1. else 0.) in
  let rows xs =
    matrix (fun i -> Iarray.get xs (((2 * i.:(0)) + i.:(1)) % Iarray.length xs))
  in
  let x = Value.of_tensor identity in
  let cotangents = Value.of_tensor (rows [: 1.125; 512.; 8192.; 0x1p-20 :]) in
  let ~value, ~cotangent:(~weight:dw, dx) =
    Fox.jit ~client ~result:`Host (Fox.vjp project) ~weight:x x ~cotangents
  in
  check value ~expected:identity;
  (* Both products multiply the rounded cotangent by an identity matrix. *)
  let expected = rows [: 1.; 512.; 7168.; 0. :] in
  check dw ~expected;
  check dx ~expected
;;

let check_collectives client =
  let%fox loss (x : (Value.t[@shape [ n ]])) : (Value.t[@shape []]) =
    let index = Value.cast (Fox.Parallel.axis_index ()) Bfloat16 in
    let y = Fox.Parallel.psum x in
    Value.mul y y |> Value.sum |> Fox.Parallel.pmean |> Value.add index
  in
  let bf16 xs = Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float) in
  let ~value, ~gradient =
    Fox.jit
      ~client
      ~result:`Host
      (Fox.grad_and_value loss)
      (Value.of_tensor (bf16 [ 2.; -3. ]))
  in
  check value ~expected:(Tensor.of_lit Bfloat16 (Bfloat16.of_float 13.));
  check gradient ~expected:(bf16 [ 4.; -6. ])
;;

let check_attention client input ~is_finite =
  let x = Value.of_typed_tensor input in
  (* Two batches of scalar queries. Reusing a key exercises accumulation in the gather
     transpose, and a large common shift tests stable softmax. *)
  let loss x =
    let q = Value.reshape x ~dims:[: 2; 3; 1 :] in
    let kv = Value.gather q ~dim:1 ~indices:(Value.indices [: 0; 1; 0 :]) in
    let scores = Value.matmul q (Value.permute kv ~axes:[: 0; 2; 1 :]) in
    let offset =
      Value.broadcast (Value.scalar_like scores 1000.) ~dims:(Value.dims scores)
    in
    let weights = Value.softmax ~dim:2 (Value.add scores offset) in
    let context = Value.matmul weights kv in
    let first = Value.slice context ~dim:1 ~start:0 ~stop:1 in
    let last = Value.slice context ~dim:1 ~start:2 ~stop:3 in
    Value.concat [ first; last ] ~dim:1 |> Value.sum
  in
  let ~value:reference, ~gradient:reference_grad =
    eval ~f:(fun () -> grad_and_value' ~f:loss ~x)
  in
  List.iter
    [ loss; remat ~f:loss ]
    ~f:(fun loss ->
      let f x = grad_and_value' ~f:loss ~x in
      let run =
        Staged.unstage
          (Fox_jit.jit (module Value) (module Value.With_gradient) ~client ~f ())
      in
      let ~value:result, ~gradient = run x in
      assert (Float.is_finite (Value.to_float_exn result));
      let type_ = Tensor.Typed.type_ input in
      Tensor.Typed.iter (Value.to_typed_tensor_exn type_ gradient) ~f:(fun x ->
        assert (is_finite x));
      check result ~expected:(Value.to_tensor_exn reference);
      check gradient ~expected:(Value.to_tensor_exn reference_grad);
      List.iter [ result; gradient ] ~f:Fox_jit.release)
;;

let check_dropout client =
  let mask = Fox_random.dropout_mask_from_key ~rate:0.1 ~dims:[: 8; 64; 384 :] in
  let run = Fox.jit ~client ~result:`Host mask in
  List.iter [ 1; 2; 1 ] ~f:(fun step ->
    let key = Fox_random.fold_in (Fox_random.key 43) step |> Fox_random.device_key in
    let expected = eval ~f:(fun () -> (mask [@fox]) key) |> Value.to_tensor_exn in
    check (run key) ~expected)
;;

let check_indices client =
  let module Input = Treeable.Tuple2 (Value) (Value.Tuple2) in
  let f (table, (mask, ids)) =
    let indices = Value.select ~mask ~on_true:ids ~on_false:(Value.indices [: 1; 0 :]) in
    grad_and_value' ~x:table ~f:(fun x -> Value.gather x ~dim:0 ~indices |> Value.sum)
  in
  let run =
    Staged.unstage (Fox_jit.jit (module Input) (module Value.With_gradient) ~client ~f ())
  in
  let batch bit =
    ( Value.of_tensor (Tensor.of_list Float [ 3.; 5. ])
    , ( Value.of_tensor (Tensor.of_list Bool [ bit; true ])
      , Value.of_tensor (Tensor.of_list Int64 [ Int64.max_value; 1L ]) ) )
  in
  (match run (batch true) with
   | exception Invalid_argument _ -> ()
   | _ -> failwith "CUDA accepted an out-of-bounds index");
  let ~value:loss, ~gradient = run (batch false) in
  check loss ~expected:(Tensor.of_lit Float 10.);
  check gradient ~expected:(Tensor.of_list Float [ 0.; 2. ]);
  List.iter [ loss; gradient ] ~f:Fox_jit.release
;;

let check_single_scatter client =
  let%fox reciprocals
    ~(indices : (Value.t[@shape [ rows; 1 ]]))
    (updates : (Value.t[@shape [ rows; 1 ]]))
    : (Value.t[@shape [ rows; 2 ]])
    =
    let scattered = Value.scatter_add_along_axis updates ~dim:(-1) ~indices ~size:2 in
    (* Reciprocals distinguish a negative zero update from the result of adding it to the
       initial positive zero. *)
    let one =
      Value.broadcast (Value.scalar_like scattered 1.) ~dims:(Value.dims scattered)
    in
    Value.div one scattered
  in
  let run = Fox.jit ~client ~result:`Host ~check_indices:false reciprocals in
  let indices = Value.of_tensor (Tensor.of_list2_exn Int64 [ [ -1L ]; [ 9L ]; [ 1L ] ]) in
  let updates =
    Value.of_tensor (Tensor.of_list2_exn Float32 [ [ 2.s ]; [ 4.s ]; [ -0.s ] ])
  in
  let inf = Float32.infinity in
  check
    (run ~indices updates)
    ~expected:
      (Tensor.of_list2_exn Float32 [ [ 0.5s; inf ]; [ inf; 0.25s ]; [ inf; inf ] ])
;;

let check_highest client =
  (* TF32 rounds 1 + 2^-12 to one. A diagonal product isolates that difference from any
     rounding due to the order of accumulation. *)
  let diagonal value =
    Tensor.init Float32 ~dims:[: 64; 64 :] ~f:(fun i ->
      if i.:(0) = i.:(1) then value else 0.s)
  in
  let%fox square (x : (Value.t[@shape [ n; n ]])) : (Value.t[@shape [ n; n ]]) =
    Value.matmul ~precision:`Highest x x
  in
  let run = Fox.jit ~client ~result:`Host square in
  check
    (run (Value.of_tensor (diagonal 1.000244140625s)))
    ~expected:(diagonal 1.00048828125s)
;;

let check_bfloat16 client =
  let vector xs = Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float) in
  let x = Value.of_tensor (vector [ 1.; 1.015625 ]) in
  let run f = Staged.unstage (Fox_jit.jit' ~client ~result:`Host ~f ()) x in
  let dot x = Value.matmul x x in
  check (run dot) ~expected:(Tensor.of_lit Bfloat16 (Bfloat16.of_float 2.03125));
  check (run (fun x -> grad' ~x ~f:dot)) ~expected:(vector [ 2.; 2.03125 ]);
  let wide_dot x = Value.matmul ~out_type:(T Float32) x x in
  check (run wide_dot) ~expected:(Tensor.of_lit Float32 2.031494140625s);
  check (run (fun x -> grad' ~x ~f:wide_dot)) ~expected:(vector [ 2.; 2.03125 ])
;;

let check_bfloat16_gemm client =
  let%fox loss
    ~(x : (Value.t[@shape [ batch; rows; inputs ]]))
    ~(weight : (Value.t[@shape [ inputs; outputs ]]))
    : (Value.t[@shape []])
    =
    Value.sum (Value.matmul x weight)
  in
  let bf16 xs ~dims =
    Tensor.of_list Bfloat16 (List.map xs ~f:Bfloat16.of_float) |> Tensor.reshape ~dims
  in
  let x = bf16 [ 1.; 1. /. 256.; -1.; 0. ] ~dims:[: 2; 2; 1 :] |> Value.of_tensor in
  let weight n = bf16 [ n ] ~dims:[: 1; 1 :] in
  let ~x:_, ~weight:gradient =
    Fox.jit ~client ~result:`Host (Fox.grad loss) ~x ~weight:(Value.of_tensor (weight 1.))
  in
  check gradient ~expected:(weight (1. /. 256.));
  let%fox product (x : (Value.t[@shape batch @ [ m; k ]]))
    : (Value.t[@shape batch @ [ m; m ]])
    =
    Value.matmul x (Value.transpose x)
  in
  (* A running BF16 sum of ones stalls at 256. The output can round to BF16 only after the
     full dot product has accumulated in Float32. *)
  let run = Fox.jit ~client ~result:`Host product in
  List.iter
    [ [::]; [: 2 :]; [: 2; 3 :] ]
    ~f:(fun batch ->
      let fill ~columns x =
        let dims = Iarray.append batch [: 64; columns :] in
        Tensor.Typed.create Bfloat16 ~dims (Bfloat16.of_float x) |> Value.of_typed_tensor
      in
      let expected = fill ~columns:64 1024. |> Value.to_tensor_exn in
      check (run (fill ~columns:1024 1.)) ~expected)
;;

let check_numeric client ~matmul ~expected =
  let f x =
    grad_and_value' ~x ~f:(fun x ->
      let ~values:selected, ~indices:_ = Value.top_k x ~k:2 in
      let weights = Value.of_tensor (Tensor.of_list Float32 [ 2.s; 1.s ]) in
      Value.sum (matmul selected weights))
  in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Value)
         (module Value.With_gradient)
         ~client
         ~result:`Host
         ~f
         ())
  in
  let input =
    Tensor.of_list2_exn
      Float32
      [ [ 1.00390625s; 1.01171875s; -1.s; 1.01171875s; 0.s ]
      ; [ 2.s; 1.s; 0.s; 0.s; 0.s ]
      ]
  in
  let ~value:total, ~gradient = run (Value.of_tensor input) in
  check total ~expected:(Tensor.of_lit Float32 expected);
  check
    gradient
    ~expected:
      (Tensor.of_list2_exn
         Float32
         [ [ 0.s; 2.s; 0.s; 1.s; 0.s ]; [ 2.s; 1.s; 0.s; 0.s; 0.s ] ])
;;

let check_extrema client =
  let%fox extrema (x : (Value.t[@shape [ rows; columns ]]))
    : low:(Value.t[@shape [ rows ]]) * high:(Value.t[@shape [ rows ]])
    =
    ~low:(Value.min x ~dims:(`Just [ 1 ])), ~high:(Value.max x ~dims:(`Just [ 1 ]))
  in
  let run = Fox.jit ~client ~result:`Host extrema in
  List.iter [ 3; 384; 16385 ] ~f:(fun width ->
    let data =
      List.init 4 ~f:(fun row ->
        List.init width ~f:(fun i ->
          if (row = 0 && i = 0) || (row = 1 && i = width - 1) || (row = 2 && i = width / 2)
          then Float.nan
          else if i = 0
          then -1.
          else 1.))
    in
    List.iter
      Type.Precision.[ Float; Float32; Bfloat16 ]
      ~f:(fun type_ ->
        let x = Tensor.of_list2_exn Float data |> Value.of_tensor in
        let x =
          eval ~f:(fun () ->
            match type_ with
            | Float -> x
            | Float32 -> Value.cast x Float32
            | Bfloat16 -> Value.cast x Bfloat16)
        in
        let ~low, ~high = run x in
        let check v ~expected =
          let actual = eval ~f:(fun () -> Value.cast v Float) |> Value.to_tensor_exn in
          let matches i =
            let x = Tensor.get_exn Float actual [: i :] in
            if i = 3 then Float.equal x expected else Float.is_nan x
          in
          if not (List.for_all [ 0; 1; 2; 3 ] ~f:matches)
          then raise_s [%message "CUDA extremum lost NaN" (actual : Tensor.t)]
        in
        check low ~expected:(-1.);
        check high ~expected:1.))
;;

let () =
  let client = Openxla.Client.gpu ~memory_fraction:0.1 () in
  assert (String.Caseless.equal (Openxla.Client.platform_name client) "cuda");
  let before = Device.bytes client in
  Device.run client;
  Attention.run client;
  Grouped_attention.run client;
  Gelu.run client;
  Layer_norm.run client;
  Ragged.run client;
  check_row_orders client;
  Qkv.run client;
  Online_loss.run client;
  check_fp8 client ~name:"E4M3FN" ~round:Value.round_e4m3fn ~midpoint:1.0625;
  check_fp8 client ~name:"E5M2" ~round:Value.round_e5m2 ~midpoint:1.125;
  check_fp8_projection client;
  Blockwise.run client;
  check_collectives client;
  check_highest client;
  check_bfloat16 client;
  check_bfloat16_gemm client;
  check_numeric
    client
    ~matmul:(fun x w -> Value.matmul ~precision:`Highest x w)
    ~expected:8.03515625s;
  check_numeric
    client
    ~matmul:(fun x w ->
      Value.matmul ~out_type:(T Float32) (Value.cast x Bfloat16) (Value.cast w Bfloat16))
    ~expected:8.046875s;
  let module Pair = Treeable.Tuple2 (Value) (Value) in
  let predict =
    Staged.unstage
      (Fox_jit.jit
         (module Pair)
         (module Pair)
         ~client
         ~result:`Host
         ~f:(fun (x, w) ->
           let y = Value.matmul x w in
           y, Value.O.(y > Value.neg y))
         ())
  in
  let x = Tensor.Typed.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 2.; 0.; -1. ] ] in
  check_attention
    client
    (Tensor.Typed.map Float32 x ~f:Float32.of_float)
    ~is_finite:Float32.is_finite;
  check_attention client x ~is_finite:Float.is_finite;
  let x = Value.of_typed_tensor x in
  let w =
    Tensor.of_list2_exn Float [ [ 1.; -1. ]; [ 0.; 2. ]; [ -1.; 1. ] ] |> Value.of_tensor
  in
  let y, positive = predict (x, w) in
  check_extrema client;
  check_indices client;
  check_single_scatter client;
  check_dropout client;
  check y ~expected:(Tensor.of_list2_exn Float [ [ -2.; 6. ]; [ 3.; -3. ] ]);
  check positive ~expected:(Tensor.of_list2_exn Bool [ [ false; true ]; [ true; false ] ]);
  let gradient =
    Staged.unstage
      (Fox_jit.jit'
         ~client
         ~result:`Host
         ~f:(fun x -> grad' ~x ~f:(fun v -> Value.sum Value.O.(v * v)))
         ())
  in
  check
    (gradient x)
    ~expected:(Tensor.of_list2_exn Float [ [ 2.; 4.; 6. ]; [ 4.; 0.; -2. ] ]);
  (* Elementwise square can reuse the freshly uploaded device copy of [x]. *)
  let square =
    Staged.unstage (Fox_jit.jit' ~client ~result:`Host ~f:(fun x -> Value.O.(x * x)) ())
  in
  let squares = Tensor.of_list2_exn Float [ [ 1.; 4.; 9. ]; [ 4.; 0.; 1. ] ] in
  check (square x) ~expected:squares;
  (* The last warm-up download may itself still hold a device buffer. Check both warm-up
     and the cached calls against the same idle client, with results live. *)
  Device.check_released client ~before;
  let results = List.init 32 ~f:(fun _ -> predict (x, w), gradient x, square x) in
  Device.check_released client ~before;
  print_s [%message "96 cached host calls returned to baseline" ~bytes:(before : int)];
  let (_, flags), _, squared = List.last_exn results in
  check squared ~expected:squares;
  check x ~expected:(Tensor.of_list2_exn Float [ [ 1.; 2.; 3. ]; [ 2.; 0.; -1. ] ]);
  check flags ~expected:(Tensor.of_list2_exn Bool [ [ false; true ]; [ true; false ] ]);
  Download.run client;
  printf "Fox JIT passed on %s\n%!" (Openxla.Client.device_kind client)
;;
