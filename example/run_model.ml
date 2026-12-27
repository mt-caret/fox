open! Core
open! Fox_core
open! Fox_models

let close ~tolerance ~expected actual =
  Float.(
    is_finite expected
    && is_finite actual
    && abs (actual - expected) <= tolerance * (1. + abs expected))
;;

let check_tensor ~backend ~name ~expected actual =
  let expected_shape = Tensor.shape expected in
  let actual_shape = Value.shape actual in
  if not (Shape.equal expected_shape actual_shape)
  then
    raise_s
      [%message
        "Unexpected output shape"
          (backend : string)
          (name : string)
          (expected_shape : Shape.t)
          (actual_shape : Shape.t)];
  Tensor.Typed.iteri (Value.to_typed_tensor_exn Float actual) ~f:(fun index actual ->
    let expected = Tensor.get_exn Float expected index in
    if not (close ~tolerance:1e-9 ~expected actual)
    then
      raise_s
        [%message
          "Non-finite or mismatched output"
            (backend : string)
            (name : string)
            (index : int iarray)
            (expected : float)
            (actual : float)])
;;

let dot x y = Tensor.mul x y |> Tensor.sum |> Tensor.item_exn Float

let check_direction ~forward ~features ~gradient =
  let direction = Layers.weight ~seed:77 (Value.dims features) in
  let loss step =
    eval ~f:(fun () ->
      Value.add features (Value.scale direction step) |> forward |> Value.sum)
    |> Value.to_float_exn
  in
  let h = 1e-5 in
  let finite_difference = (loss h -. loss (-.h)) /. (2. *. h) in
  let derivative = dot gradient (Value.to_tensor_exn direction) in
  if not (close ~tolerance:1e-7 ~expected:finite_difference derivative)
  then
    raise_s
      [%message
        "Gradient disagrees with central differences"
          (derivative : float)
          (finite_difference : float)];
  ~derivative, ~finite_difference
;;

let check_inference (type a) ~split (model : a Model.t) ~client =
  let bind_indices input =
    let ~features, ~pack = split input in
    ~features, ~forward:(Fn.compose (model.forward [@fox]) pack)
  in
  let input_spec = Fox.Fn.input model.forward in
  let output_spec = Fox.Fn.output model.forward in
  let%fox f (input : (a[@fox.spec input_spec]))
    : logits:(Value.t[@fox.spec output_spec]) * gradient:Value.t
    =
    (* Bind the indices inside the trace so they remain runtime inputs to the JIT. Pulling
       back ones differentiates the sum of all logits. *)
    let ~features:primal, ~forward = bind_indices input in
    let logits, pullback = vjp' ~primal ~f:forward in
    let ones = Value.broadcast (Value.of_float 1.) ~dims:(Value.dims logits) in
    ~logits, ~gradient:(pullback ones)
  in
  let ~logits, ~gradient = eval ~f:(fun () -> (f [@fox]) model.input) in
  let check_logits backend =
    check_tensor ~backend ~name:"logits" ~expected:model.expected
  in
  check_logits "eager" logits;
  let gradient = Value.to_tensor_exn gradient in
  let check backend (~logits, ~gradient:actual_gradient) =
    check_logits backend logits;
    check_tensor ~backend ~name:"gradient" ~expected:gradient actual_gradient
  in
  Check_torch.run ~check ~f:(fun () -> (f [@fox]) model.input);
  let jit = Fox.jit ~client ~result:`Host f in
  check "JIT" (jit model.input);
  let ~features, ~forward = bind_indices model.input in
  let ~derivative, ~finite_difference = check_direction ~features ~forward ~gradient in
  let gradient_norm = Float.sqrt (dot gradient gradient) in
  print_endline model.summary;
  print_s
    [%message
      "Inference checks passed"
        ~jit_device:(Openxla.Client.device_kind client : string)
        ~logits:(Value.to_tensor_exn logits : Tensor.t)
        (gradient_norm : float)
        (derivative : float)
        (finite_difference : float)]
;;

let make_command ~split ~training (model : _ Model.t) =
  Command.basic ~summary:model.summary
  @@
  let%map_open.Command cuda =
    flag "-cuda" no_arg ~doc:" Run the XLA computation on CUDA (default CPU)"
  and train =
    flag "-train" no_arg ~doc:" Train on the real dataset (download on first use)"
  and check = flag "-check-training" no_arg ~doc:" Check training on a small offline task"
  and steps =
    flag "-steps" (optional int) ~doc:"N Override the number of training steps"
  in
  fun () ->
    if check && train then invalid_arg "Choose either -train or -check-training";
    if Option.is_some steps && not train then invalid_arg "-steps requires -train";
    Option.iter steps ~f:(fun n -> if n <= 0 then invalid_arg "-steps must be positive");
    let client =
      match cuda with
      | true -> Openxla.Client.gpu ~memory_fraction:0.1 ()
      | false -> Openxla.Client.cpu ()
    in
    if check || train
    then (
      print_endline model.summary;
      Run_training.run training ~client ~steps ~check)
    else check_inference ~split model ~client
;;

let command = make_command ~split:(fun features -> ~features, ~pack:Fn.id)

let indexed_command =
  make_command ~split:(fun (~features, ~indices) ->
    ~features, ~pack:(fun features -> ~features, ~indices))
;;
