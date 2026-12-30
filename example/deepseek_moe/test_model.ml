open! Core
open! Fox_core

let config =
  { (Model.Config.tiny ~vocabulary:3) with
    context = 4
  ; width = 8
  ; heads = 2
  ; dense_width = 12
  ; routed_experts = 4
  ; experts_per_token = 2
  ; expert_width = 4
  }
;;

let weights = Model.create ~config ~seed:415

let%expect_test "device initialization shares samplers without repeating a matrix" =
  let client = Openxla.Client.cpu () in
  let sample () =
    let leaves =
      Model.create_on_device ~client ~config ~seed:415
      |> Model.tree_of_t
      |> Value_tree.flatten
    in
    Exn.protect
      ~finally:(fun () -> List.iter leaves ~f:Fox_jit.release)
      ~f:(fun () ->
        let resident = List.count leaves ~f:Fox_jit.is_device in
        let matrices =
          List.filter_map leaves ~f:(fun x ->
            if Iarray.length (Value.dims x) > 1
            then Some (Value.to_tensor_exn x)
            else None)
        in
        ~resident, ~matrices)
  in
  let ~resident, ~matrices = sample () in
  let duplicates =
    List.cartesian_product matrices matrices
    |> List.count ~f:(fun (x, y) -> (not (phys_equal x y)) && Tensor.allclose x y)
  in
  print_s
    [%message (resident : int) ~matrices:(List.length matrices : int) (duplicates : int)];
  [%expect {| ((resident 27) (matrices 20) (duplicates 0)) |}];
  let ~resident:_, ~matrices:again = sample () in
  let repeats = List.for_all2_exn matrices again ~f:Tensor.allclose in
  print_s [%message (repeats : bool)];
  [%expect {| (repeats true) |}]
;;

let%expect_test "DeepSeekMoE configurations include one dense layer and untied embeddings"
  =
  let show config =
    let ~total, ~active = Model.Config.parameter_counts config in
    print_s [%message (total : int) (active : int)]
  in
  show Model.Config.deepseek_moe_16b;
  [%expect {| ((total 16375728128) (active 2828650496)) |}];
  show (Model.Config.tiny ~vocabulary:65);
  [%expect {| ((total 1350208) (active 281152)) |}];
  show config;
  [%expect {| ((total 2376) (active 1992)) |}];
  let actual =
    Model.tree_of_t weights
    |> Value_tree.flatten
    |> List.sum (module Int) ~f:(fun x -> Iarray.fold (Value.dims x) ~init:1 ~f:( * ))
  in
  print_s [%message (actual : int)];
  [%expect {| (actual 2376) |}]
;;

let ids xs =
  Tensor.indices xs |> Tensor.reshape ~dims:[: 1; Iarray.length xs :] |> Value.of_tensor
;;

let%expect_test "later tokens can change routing without affecting earlier predictions" =
  let forward = Model.forward ~config ~routing:(Model.Routing.Tiled 3) ~bf16:false in
  let predict = Fox.jit ~result:`Host forward in
  let show values =
    let ids = ids values in
    let ~logits, ~balance = predict weights ids in
    let ~logits:eager, ~balance:aux = eval ~f:(fun () -> (forward [@fox]) weights ids) in
    let check ~expected ~actual =
      if not (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual))
      then raise_s [%message (expected : Value.t) (actual : Value.t)]
    in
    check ~expected:eager ~actual:logits;
    check ~expected:aux ~actual:balance;
    let round = Float.round_decimal ~decimal_digits:4 in
    let logits =
      Value.to_typed_tensor_exn Float32 logits
      |> Tensor.Typed.map Float ~f:(fun x -> round (Float32.to_float x))
      |> Tensor.of_typed
    in
    let balance = round (Value.to_float_exn balance) in
    print_s [%message (logits : Tensor.t) (balance : float)]
  in
  show [: 1; 0; 2; 1 :];
  [%expect
    {|
    ((logits
      (((0.0047 -0.0845 0.0022) (-0.0449 0.0948 0.0934) (0.0047 -0.0177 -0.0766)
        (0.0057 -0.0878 -0.0054))))
     (balance 2.014))
    |}];
  show [: 1; 0; 1; 0 :];
  [%expect
    {|
    ((logits
      (((0.0047 -0.0845 0.0022) (-0.0449 0.0948 0.0934) (0.0047 -0.0863 -0.0028)
        (-0.0449 0.0948 0.0931))))
     (balance 2.0258))
    |}]
;;
