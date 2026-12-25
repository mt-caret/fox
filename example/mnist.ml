open! Core
open! Fox_core

module Dataset = struct
  type t =
    { x : Tensor.Just_shape.t
    ; y : Tensor.Just_shape.t
    }
  [@@deriving sexp_of]

  let length t = Tensor.length t.y

  let load ~header_length path =
    let contents =
      In_channel.with_file path ~f:(fun in_channel ->
        let size = Int64.to_int_exn (In_channel.length in_channel) - header_length in
        let bigstring = Bigstring.create size in
        Bigstring_unix.really_pread
          ~offset:header_length
          (Core_unix.descr_of_in_channel in_channel)
          bigstring;
        bigstring)
    in
    Tensor.init
      Float
      ~dims:[: Bigstring.length contents :]
      ~f:(fun index -> Bigstring.get contents index.:(0) |> Char.to_int |> Int.to_float)
  ;;

  let load ~x ~y =
    { x = load ~header_length:16 x |> Tensor.reshape ~dims:[: -1; 28; 28 :]
    ; y = load ~header_length:8 y
    }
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
    { h1 : Value.t
    ; b1 : Value.t
    ; h2 : Value.t
    ; b2 : Value.t
    ; h3 : Value.t
    ; b3 : Value.t
    }
  [@@deriving typed_fields, sexp_of]

  let field_treeable (type a) (local_ (field : a Typed_field.t))
    : (a -> Value_tree.t) * (module Treeable.S with type t = a)
    =
    match field with
    | H1 -> Value.tree_of_t, (module Value)
    | B1 -> Value.tree_of_t, (module Value)
    | H2 -> Value.tree_of_t, (module Value)
    | B2 -> Value.tree_of_t, (module Value)
    | H3 -> Value.tree_of_t, (module Value)
    | B3 -> Value.tree_of_t, (module Value)
  ;;

  include functor Treeable.Of_typed_fields

  let create ~rng =
    { h1 = Tensor.normal ~dims:[: 784; 128 :] ~rng () |> Value.of_tensor
    ; b1 = Tensor.zeros ~dims:[: 128 :] |> Value.of_tensor
    ; h2 = Tensor.normal ~dims:[: 128; 64 :] ~rng () |> Value.of_tensor
    ; b2 = Tensor.zeros ~dims:[: 64 :] |> Value.of_tensor
    ; h3 = Tensor.normal ~dims:[: 64; 10 :] ~rng () |> Value.of_tensor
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

  let linear ~h ~b ~bs x =
    let open Value.O in
    let b = Value.broadcast b ~dims:(Iarray.append [: bs :] (Value.dims b)) in
    Value.matmul x h + b
  ;;

  let run { h1; b1; h2; b2; h3; b3 } x =
    match Value.dims x with
    | [: bs; 784 :] ->
      let x (* bs x 128 *) = linear ~h:h1 ~b:b1 ~bs x |> Value.sigmoid in
      let x (* bs x 64 *) = linear ~h:h2 ~b:b2 ~bs x |> Value.sigmoid in
      let x (* bs x 10 *) = linear ~h:h3 ~b:b3 ~bs x |> Value.softmax ~dim:1 in
      x
    | _ -> raise_s [%message "Invalid input dimensions" ~dims:(Value.dims x : int iarray)]
  ;;

  let cross_entropy_loss t ~x ~y =
    let open Value.O in
    let y_hat = run t x in
    let eps = 1e-9 |> Value.of_float |> Value.broadcast ~dims:(Value.dims y) in
    Value.sum ~dims:(`Just [ 1 ]) (-y * Value.log (y_hat + eps)) |> Value.mean
  ;;
end

let seed = 42
let batch_size = 128
let learning_rate = 0.01

module Input = Treeable.Tuple2 (Model) (Value.Tuple2)

let loss_and_grad (model, (x, y)) =
  grad_and_value
    (module Model)
    ~f:(fun model -> Model.cross_entropy_loss model ~x ~y)
    ~x:model
;;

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

let train ~client initial =
  let train =
    Dataset.load ~x:"mnist/train-images-idx3-ubyte" ~y:"mnist/train-labels-idx1-ubyte"
  in
  print_s [%sexp (train : Dataset.t)];
  let test =
    Dataset.load ~x:"mnist/t10k-images-idx3-ubyte" ~y:"mnist/t10k-labels-idx1-ubyte"
  in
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
  let dataset_loss =
    Staged.unstage
      (Fox_jit.jit
         (module Input)
         (module Value)
         ~client
         ~result:`Host
         ~f:(fun (model, (x, y)) -> Model.cross_entropy_loss model ~x ~y)
         ())
  in
  let eval_batch = batch_values ~images:test.x ~labels:test.y in
  with_training ~client initial ~f:(fun ~model ~step ~transfers:_ ->
    let print_dataset_loss () =
      let loss = dataset_loss (!model, eval_batch) in
      print_s [%message "test dataset loss" (loss : Value.t)]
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
  and check =
    flag "-check" no_arg ~doc:" Compare three updates with host SGD using synthetic data"
  in
  fun () ->
    let client =
      match cuda with
      | true -> Openxla.Client.gpu ~memory_fraction:0.1 ()
      | false -> Openxla.Client.cpu ()
    in
    let initial = Model.create ~rng:(Splittable_random.of_int seed) in
    match check with
    | true -> check_updates ~client initial
    | false -> train ~client initial
;;
