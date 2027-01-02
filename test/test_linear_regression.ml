open! Core
open! Fox_core

let round_value v =
  let tensor = Value.to_tensor_exn v in
  let rounded =
    Tensor.init Float ~dims:(Tensor.dims tensor) ~f:(fun idx ->
      Tensor.get_exn Float tensor idx |> Float.round_significant ~significant_digits:12)
  in
  Value.to_string (Value.of_tensor rounded)
;;

let%expect_test "linear regression" =
  let num_features = 2 in
  let num_examples = 10 in
  let num_iters = 100 in
  let learning_rate = 0.01 in
  let rng = Splittable_random.of_int 0 in
  let x = Tensor.normal ~dims:[: num_examples; num_features :] ~rng () in
  let true_params = Tensor.normal ~dims:[: num_features :] ~rng () in
  let y =
    Tensor.O.(
      Tensor.matmul x true_params
      + Tensor.normal ~dims:[: num_examples :] ~std:1e-2 ~rng ())
  in
  let loss weights =
    let open Value.O in
    let error = Value.of_tensor y - Value.matmul (Value.of_tensor x) weights in
    Value.mean (error * error)
  in
  let weights = ref (Tensor.normal ~dims:[: num_features :] ~rng ()) in
  let loss_grad x = grad' ~f:loss ~x in
  let expr = build_expr' ~f:loss ~in_dims:[: num_features :] in
  Expr.to_string_hum expr ~value_to_string:round_value |> print_endline;
  [%expect
    {|
    v_0[2]: float ->
    consts:
      c_0[10,2]: float = (Tensor((0.399956426337 1.16023680738)(1.14616984445 -0.275082602582)(-0.794292069309 -0.796916201007)(0.371835867901 0.0825253033133)(-0.640823054843 -0.972395618004)(-0.245314654962 0.329435950582)(-0.497457095013 -0.518655222183)(-0.492026796755 -0.300111983078)(-2.22195433373 0.666541811349)(0.458720357931 0.00107282862522))(dims(10 2))(type_ Float))
      c_1[10]: float = (Tensor(-0.0064666378598 1.96656779295 -0.8220201898 0.55321043274 -0.47887754773 -0.594195294158 -0.479101132935 -0.606159746198 -3.88885576958 0.723747841938)(dims(10))(type_ Float))
      c_2[]: float = (Tensor 10 Float)
    v_1[10]: float = matmul c_0 v_0;
    v_2[10]: float = sub c_1 v_1;
    v_3[10]: float = mul v_2 v_2;
    v_4[]: float = sum v_3 dims=all keep_dims=false;
    v_5[]: float = broadcast c_2 dims=[];
    v_6[]: float = div v_4 v_5;
    ( v_6 )
    |}];
  let _y, f_jvp = eval ~f:(fun () -> vjp' ~f:loss ~primal:(Value.of_tensor !weights)) in
  let expr = build_expr' ~f:f_jvp ~in_dims:[::] in
  Expr.to_string_hum expr ~value_to_string:round_value |> print_endline;
  [%expect
    {|
    v_0[]: float ->
    consts:
      c_0[]: float = (Tensor 10 Float)
      c_1[10]: float = (Tensor(-0.229875073679 4.34637617309 -1.64277036195 1.18116421459 -0.864667818074 -1.33051719793 -0.976724348559 -1.27693627566 -8.61412941188 1.58293823082)(dims(10))(type_ Float))
      c_2[10,2]: float = (Tensor((0.399956426337 1.16023680738)(1.14616984445 -0.275082602582)(-0.794292069309 -0.796916201007)(0.371835867901 0.0825253033133)(-0.640823054843 -0.972395618004)(-0.245314654962 0.329435950582)(-0.497457095013 -0.518655222183)(-0.492026796755 -0.300111983078)(-2.22195433373 0.666541811349)(0.458720357931 0.00107282862522))(dims(10 2))(type_ Float))
    v_1[]: float = div v_0 c_0;
    v_2[1]: float = reshape v_1 dims=[1];
    v_3[10]: float = broadcast v_2 dims=[10];
    v_4[10]: float = mul c_1 v_3;
    v_5[10]: float = mul c_1 v_3;
    v_6[10]: float = add v_4 v_5;
    v_7[10]: float = neg v_6;
    v_8[2,10]: float = transpose c_2;
    v_9[2]: float = matmul v_8 v_7;
    ( v_9 )
    |}];
  for i = 0 to num_iters do
    let grads =
      eval ~f:(fun () -> loss_grad (Value.of_tensor !weights)) |> Value.to_tensor_exn
    in
    weights := Tensor.sub !weights (Tensor.scale grads learning_rate);
    let loss =
      eval ~f:(fun () -> loss (Value.of_tensor !weights))
      |> Value.to_float_exn
      |> Float.round_significant ~significant_digits:12
    in
    if i mod 10 = 0 then print_s [%message "" (i : int) (loss : float)]
  done;
  [%expect
    {|
    ((i 0) (loss 10.1547296046))
    ((i 10) (loss 7.38631852925))
    ((i 20) (loss 5.39061084479))
    ((i 30) (loss 3.94919521161))
    ((i 40) (loss 2.90580400881))
    ((i 50) (loss 2.14857184994))
    ((i 60) (loss 1.59736789818))
    ((i 70) (loss 1.1947496744))
    ((i 80) (loss 0.899501940081))
    ((i 90) (loss 0.682021003273))
    ((i 100) (loss 0.521016563024))
    |}]
;;
