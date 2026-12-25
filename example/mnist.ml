open! Core
open! Fox_core
open! Fox_datasets
open! Fox_models

module Dataset = struct
  type t =
    { x : Tensor.Just_shape.t
    ; y : Tensor.Just_shape.t
    }
  [@@deriving sexp_of]

  let length t = Tensor.length t.y

  let of_bytes ~images ~labels =
    let tensor bytes =
      Tensor.init
        Float
        ~dims:[: String.length bytes :]
        ~f:(fun index -> Char.to_int bytes.[index.:(0)] |> Int.to_float)
    in
    { x = tensor images |> Tensor.reshape ~dims:[: -1; 28; 28 :]; y = tensor labels }
  ;;

  let load ~download =
    let data : Datasets.mnist =
      match download with
      | true -> Datasets.mnist ()
      | false ->
        let read path header = String.drop_prefix (In_channel.read_all path) header in
        { train_images = read "mnist/train-images-idx3-ubyte" 16
        ; train_labels = read "mnist/train-labels-idx1-ubyte" 8
        ; test_images = read "mnist/t10k-images-idx3-ubyte" 16
        ; test_labels = read "mnist/t10k-labels-idx1-ubyte" 8
        }
    in
    ( of_bytes ~images:data.train_images ~labels:data.train_labels
    , of_bytes ~images:data.test_images ~labels:data.test_labels )
  ;;

  let print { x; y } ~i =
    let n = Tensor.get_exn Float y [: i :] |> Int.of_float in
    print_endline [%string "Label: %{n#Int}"];
    let x = Tensor.left_slice x ~indices:[: i :] in
    let image =
      List.range 0 28
      |> List.map ~f:(fun row ->
        List.range 0 28
        |> List.map ~f:(fun col ->
          let pixel = Tensor.get_exn Float x [: row; col :] in
          let pixel = 255 - Int.of_float (pixel /. 255. *. 23.) in
          [%string "\027[48;5;%{pixel#Int}m "])
        |> String.concat)
      |> String.concat ~sep:"\027[49m\n"
    in
    print_endline [%string "%{image}\027[49m"]
  ;;
end

module Model = struct
  type t =
    { h1 : Value.t [@shape [ 784; 128 ]]
    ; b1 : Value.t [@shape [ 128 ]]
    ; h2 : Value.t [@shape [ 128; 64 ]]
    ; b2 : Value.t [@shape [ 64 ]]
    ; h3 : Value.t [@shape [ 64; 10 ]]
    ; b3 : Value.t [@shape [ 10 ]]
    }
  [@@deriving fox, sexp_of]

  let create ~rng =
    let weights inputs outputs =
      let std = Float.sqrt (2. /. Float.of_int (inputs + outputs)) in
      Tensor.normal ~dims:[: inputs; outputs :] ~std ~rng () |> Value.of_tensor
    in
    { h1 = weights 784 128
    ; b1 = Tensor.zeros ~dims:[: 128 :] |> Value.of_tensor
    ; h2 = weights 128 64
    ; b2 = Tensor.zeros ~dims:[: 64 :] |> Value.of_tensor
    ; h3 = weights 64 10
    ; b3 = Tensor.zeros ~dims:[: 10 :] |> Value.of_tensor
    }
  ;;

  let to_list { h1; b1; h2; b2; h3; b3 } = [ h1; b1; h2; b2; h3; b3 ]

  let map t ~f =
    { h1 = f t.h1; b1 = f t.b1; h2 = f t.h2; b2 = f t.b2; h3 = f t.h3; b3 = f t.b3 }
  ;;

  let map2 t1 t2 ~f =
    { h1 = f t1.h1 t2.h1
    ; b1 = f t1.b1 t2.b1
    ; h2 = f t1.h2 t2.h2
    ; b2 = f t1.b2 t2.b2
    ; h3 = f t1.h3 t2.h3
    ; b3 = f t1.b3 t2.b3
    }
  ;;

  let%fox linear
    ~(h : (Value.t[@shape [ inputs; outputs ]]))
    ~(b : (Value.t[@shape [ outputs ]]))
    (x : (Value.t[@shape [ batch; inputs ]]))
    : (Value.t[@shape [ batch; outputs ]])
    =
    let y = Value.matmul x h in
    Value.add y (Value.broadcast b ~dims:(Value.dims y))
  ;;

  let%fox run (model : t) ~(x : (Value.t[@shape [ batch; 784 ]]))
    : (Value.t[@shape [ batch; 10 ]])
    =
    let { h1; b1; h2; b2; h3; b3 } = model in
    let hidden1 : (Value.t[@shape [ batch; 128 ]]) =
      (linear [@fox]) ~h:h1 ~b:b1 x |> Value.sigmoid
    in
    let hidden2 : (Value.t[@shape [ batch; 64 ]]) =
      (linear [@fox]) ~h:h2 ~b:b2 hidden1 |> Value.sigmoid
    in
    (linear [@fox]) ~h:h3 ~b:b3 hidden2
  ;;
end

let%fox loss
  (model : Model.t)
  (x : (Value.t[@shape [ batch; 784 ]]))
  (y : (Value.t[@shape [ batch; 10 ]]))
  : (Value.t[@shape []])
  =
  Training.cross_entropy ((Model.run [@fox]) model ~x) y
;;

let seed = 42
let batch_size = 128
let learning_rate = 1.

module Input = Treeable.Tuple2 (Model) (Value.Tuple2)

let%fox objective_and_grad
  (model : Model.t)
  ~(x : (Value.t[@shape [ batch; 784 ]]))
  ~(y : (Value.t[@shape [ batch; 10 ]]))
  : (Value.t[@shape []]) * Model.t
  =
  let step =
    Fox.grad_and_value
      [%fox
        fun [@name "objective"] (params : Model.t) : Value.t -> (loss [@fox]) params x y]
  in
  (step [@fox]) model
;;

let loss_and_grad (model, (x, y)) = Fox.Fn.call objective_and_grad (model, ~x, ~y)

let update model grad =
  Model.map2 model grad ~f:(fun a b -> Value.O.(a - Value.scale b learning_rate))
;;

let train_step ((model, _) as input) =
  let loss, grad = loss_and_grad input in
  let means = Model.map grad ~f:(fun x -> Value.mean Value.O.(x * x)) |> Model.to_list in
  let mean_squared_gradient =
    List.reduce_exn means ~f:Value.add
    |> fun x -> Value.scale x (1. /. Float.of_int (List.length means))
  in
  update model grad, (loss, mean_squared_gradient)
;;

let with_training ~client initial ~f =
  let transfers = Fox_jit.Transfers.create () in
  let run =
    Staged.unstage
      (Fox_jit.jit
         (module Input)
         (module Treeable.Tuple2 (Model) (Value.Tuple2))
         ~client
         ~transfers
         ~donate:(fun (model, _) -> Model.to_list model)
         ~f:train_step
         ())
  in
  let model =
    let uploaded = ref [] in
    match
      Model.map initial ~f:(fun value ->
        let value = Fox_jit.device_put ~client ~transfers value in
        uploaded := value :: !uploaded;
        value)
    with
    | model -> ref model
    | exception exn ->
      List.iter !uploaded ~f:Fox_jit.release;
      raise exn
  in
  let step batch =
    let next, (loss, mean_squared_gradient) = run (!model, batch) in
    model := next;
    Exn.protect
      ~finally:(fun () ->
        Fox_jit.release loss;
        Fox_jit.release mean_squared_gradient)
      ~f:(fun () -> Value.to_float_exn loss, Value.to_float_exn mean_squared_gradient)
  in
  Exn.protect
    ~finally:(fun () -> List.iter (Model.to_list !model) ~f:Fox_jit.release)
    ~f:(fun () -> f ~model ~step ~transfers)
;;

let check_updates ~client initial =
  (* Compare against the original training loop, which ran the update on the host. *)
  let host_grad =
    Staged.unstage
      (Fox_jit.jit
         (module Input)
         (module Treeable.Tuple2 (Value) (Model))
         ~client
         ~result:`Host
         ~f:loss_and_grad
         ())
  in
  let x =
    Tensor.normal ~dims:[: 8; 784 :] ~rng:(Splittable_random.of_int seed) ()
    |> Value.of_tensor
  in
  let y =
    Tensor.init Float ~dims:[: 8; 10 :] ~f:(fun i -> if i.:(0) = i.:(1) then 1. else 0.)
    |> Value.of_tensor
  in
  with_training ~client initial ~f:(fun ~model ~step ~transfers ->
    let initial_elements = Fox_jit.Transfers.uploaded_elements transfers in
    let reference = ref initial in
    for _ = 1 to 3 do
      let expected, grad = host_grad (!reference, (x, y)) in
      reference := eval ~f:(fun () -> update !reference grad);
      let loss, mean_squared_gradient = step (x, y) in
      assert (Float.is_finite mean_squared_gradient);
      assert (Float.(abs (loss - Value.to_float_exn expected) < 1e-8))
    done;
    (* The two diagnostics are the only downloads before the final comparison. *)
    [%test_eq: int] (Fox_jit.Transfers.downloads transfers) 6;
    [%test_eq: int] (Fox_jit.Transfers.downloaded_elements transfers) 6;
    let uploaded = Fox_jit.Transfers.uploaded_elements transfers - initial_elements in
    (* Each step sends the images, labels and a handful of scalar constants. *)
    assert (uploaded <= 3 * ((8 * (784 + 10)) + 64));
    print_s [%message "Three training steps" (transfers : Fox_jit.Transfers.t)];
    List.iter2_exn
      (Model.to_list !model)
      (Model.to_list !reference)
      ~f:(fun actual expected ->
        assert (
          Tensor.allclose (Value.to_tensor_exn actual) (Value.to_tensor_exn expected))))
;;

let train ~client ~download initial =
  let train, test = Dataset.load ~download in
  print_s [%sexp (train : Dataset.t)];
  print_s [%sexp (test : Dataset.t)];
  Dataset.print train ~i:0;
  let batch_values ~images ~labels =
    let x =
      Tensor.reshape images ~dims:[: -1; 28 * 28 :]
      |> Tensor.to_typed_exn Float
      |> Tensor.Typed.map Float ~f:(fun x -> x /. 255.)
      |> Value.of_typed_tensor
    in
    let y =
      Tensor.Typed.init
        Float
        ~dims:[: Tensor.length labels; 10 :]
        ~f:(fun index ->
          let label = Tensor.get_exn Float labels [: index.:(0) :] |> Float.to_int in
          if label = index.:(1) then 1. else 0.)
      |> Value.of_typed_tensor
    in
    x, y
  in
  let evaluate =
    Staged.unstage
      (Fox_jit.jit
         (module Input)
         (module Value.Tuple2)
         ~client
         ~result:`Host
         ~f:(fun (model, (x, y)) ->
           let logits = (Model.run [@fox]) model ~x in
           Training.cross_entropy logits y, logits)
         ())
  in
  let eval_batch = batch_values ~images:test.x ~labels:test.y in
  with_training ~client initial ~f:(fun ~model ~step ~transfers:_ ->
    let print_dataset_loss () =
      let loss, logits = evaluate (!model, eval_batch) in
      let accuracy = Training.accuracy logits ~targets:(snd eval_batch) in
      print_s
        [%message "MNIST test" ~loss:(Value.to_float_exn loss : float) (accuracy : float)]
    in
    let n = Dataset.length train in
    for i = 0 to ((n + batch_size - 1) / batch_size) - 1 do
      if i mod 100 = 0 then print_dataset_loss ();
      let pos = i * batch_size in
      let len = Int.min batch_size (n - pos) in
      let batch =
        batch_values
          ~images:(Tensor.sub_left train.x ~pos ~len)
          ~labels:(Tensor.sub_left train.y ~pos ~len)
      in
      let loss, mean_squared_gradient = step batch in
      print_s [%message (loss : float) (mean_squared_gradient : float)]
    done;
    print_dataset_loss ())
;;

let command =
  Command.basic ~summary:"MNIST training with device-resident weights"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Run on CUDA"
  and download =
    flag "-download" no_arg ~doc:" Use the cached MNIST dataset, downloading it if needed"
  and check =
    flag "-check" no_arg ~doc:" Compare three updates with host SGD using synthetic data"
  in
  fun () ->
    if download && check then invalid_arg "Choose either -download or -check";
    let client =
      match cuda with
      | true -> Openxla.Client.gpu ~memory_fraction:0.1 ()
      | false -> Openxla.Client.cpu ()
    in
    let initial = Model.create ~rng:(Splittable_random.of_int seed) in
    match check with
    | true -> check_updates ~client initial
    | false -> train ~client ~download initial
;;
