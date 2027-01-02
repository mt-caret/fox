open! Core
open! Ox
open! Fox_core

let with_checkpoint ~f =
  let path = Filename_unix.temp_file "clover" ".ckpt" in
  Exn.protect ~f:(fun () -> f path) ~finally:(fun () -> Core_unix.unlink path)
;;

let with_cpus ~count ~f =
  let client = Openxla.Client.cpus ~count in
  Exn.protect ~f:(fun () -> f client) ~finally:(fun () -> Openxla.Client.shutdown client)
;;

let rounded x = Float.round_decimal x ~decimal_digits:4

let train trainer ~updates =
  for _ = 1 to updates do
    ignore (trainer.Step.train_step () : float)
  done;
  rounded (trainer.validation_loss ())
;;

let%expect_test "changing microbatch size and replica count preserves the validation set" =
  let recipe = Recipe.create Tiny in
  let seed = 42 in
  let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
  let initial = Step.initial ~recipe ~seed ~scan:false in
  let score ~replicas ~micro_batch_size =
    with_cpus ~count:replicas ~f:(fun client ->
      Step.with_trainer
        ~client
        ~recipe:(Recipe.create ~micro_batch_size Tiny)
        ~execution:Clover_model.Execution.float32
        ~shard_optimizer:false
        ~online_loss:false
        ~data
        ~seed
        ~start:0
        (Step.Host initial)
        ~f:(fun trainer ->
          let first = rounded (trainer.validation_loss ()) in
          let repeated = rounded (trainer.validation_loss ()) in
          print_s [%message (first : float) (repeated : float)]))
  in
  score ~replicas:1 ~micro_batch_size:8;
  [%expect {| ((first 4.1512) (repeated 4.1512)) |}];
  score ~replicas:1 ~micro_batch_size:1;
  [%expect {| ((first 4.1512) (repeated 4.1512)) |}];
  score ~replicas:2 ~micro_batch_size:2;
  [%expect {| ((first 4.1512) (repeated 4.1512)) |}]
;;

let%expect_test "resume restores Adam, the schedule and the next sampled window" =
  with_cpus ~count:1 ~f:(fun client ->
    with_checkpoint ~f:(fun path ->
      let recipe = Recipe.create Tiny in
      let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
      let run =
        Step.with_trainer
          ~client
          ~recipe
          ~execution:Clover_model.Execution.float32
          ~shard_optimizer:false
          ~online_loss:false
          ~data
      in
      let seed = 42 in
      let initial = Step.initial ~recipe ~seed ~scan:false in
      let expected =
        run ~seed ~start:0 (Step.Host initial) ~f:(fun trainer ->
          let before = rounded (trainer.validation_loss ()) in
          let after = train trainer ~updates:12 in
          print_s [%message (before : float) (after : float)];
          [%expect {| ((before 4.1512) (after 3.4119)) |}];
          trainer.save ~path;
          train trainer ~updates:3)
      in
      let ~step, ~seed, ~state = Step.load_exn ~recipe ~scan:false ~path in
      print_s [%message (step : int) (seed : int)];
      [%expect {| ((step 12) (seed 42)) |}];
      let resumed = run ~seed ~start:step (Step.Host state) ~f:(train ~updates:3) in
      print_s [%message (expected : float) (resumed : float)];
      [%expect {| ((expected 3.2092) (resumed 3.2092)) |}]))
;;

let%expect_test "two accumulated microbatches with sharded Adam agree with one larger \
                 microbatch"
  =
  with_cpus ~count:2 ~f:(fun client ->
    let run ~shard_optimizer ~micro_batch_size =
      let recipe = Recipe.create ~micro_batch_size Tiny in
      let seed = 42 in
      let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
      let state = Step.initial ~recipe ~seed ~scan:false in
      Step.with_trainer
        ~client
        ~recipe
        ~execution:Clover_model.Execution.float32
        ~shard_optimizer
        ~online_loss:false
        ~data
        ~seed
        ~start:0
        (Step.Host state)
        ~f:(fun trainer ->
          for _ = 1 to 7 do
            ignore (trainer.train_step () : float)
          done;
          let loss = rounded (trainer.train_step ()) in
          let state =
            with_checkpoint ~f:(fun path ->
              trainer.save ~path;
              let ~step:_, ~seed:_, ~state = Step.load_exn ~recipe ~scan:false ~path in
              state)
          in
          ~loss, ~state)
    in
    let ~loss:replicated, ~state:expected =
      run ~shard_optimizer:false ~micro_batch_size:4
    in
    let ~loss:sharded, ~state:actual = run ~shard_optimizer:true ~micro_batch_size:2 in
    let leaves state = Step.State.tree_of_t state |> Value_tree.flatten in
    List.iteri
      (List.zip_exn (leaves expected) (leaves actual))
      ~f:(fun index (a, b) ->
        if not (Tensor.allclose (Value.to_tensor_exn a) (Value.to_tensor_exn b))
        then raise_s [%message "Mismatched optimizer state" (index : int)]);
    print_s [%message (replicated : float) (sharded : float)];
    [%expect {| ((replicated 3.7832) (sharded 3.7832)) |}])
;;

let%expect_test "both moment layouts start with the same replicated weights" =
  with_cpus ~count:2 ~f:(fun client ->
    let recipe = Recipe.create Tiny in
    let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
    let run ~shard_optimizer ~scan =
      Step.with_trainer
        ~client
        ~recipe
        ~execution:Clover_model.Execution.float32
        ~shard_optimizer
        ~online_loss:false
        ~data
        ~seed:42
        ~start:0
        (Step.On_device { scan })
        ~f:(fun trainer ->
          let before = rounded (trainer.validation_loss ()) in
          let after = train ~updates:4 trainer in
          print_s [%message (before : float) (after : float)])
    in
    run ~shard_optimizer:false ~scan:false;
    [%expect {| ((before 4.1321) (after 3.9609)) |}];
    run ~shard_optimizer:true ~scan:false;
    [%expect {| ((before 4.1321) (after 3.9609)) |}];
    run ~shard_optimizer:false ~scan:true;
    [%expect {| ((before 4.1321) (after 3.9609)) |}];
    run ~shard_optimizer:true ~scan:true;
    [%expect {| ((before 4.1321) (after 3.9609)) |}])
;;

let%expect_test "stacked weights from either initializer resume with sharded Adam" =
  with_cpus ~count:2 ~f:(fun client ->
    with_checkpoint ~f:(fun path ->
      let recipe = Recipe.create ~micro_batch_size:2 Tiny in
      let seed = 42 in
      let initial = Step.initial ~recipe ~seed ~scan:true in
      let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
      let run =
        Step.with_trainer
          ~client
          ~recipe
          ~execution:{ Clover_model.Execution.float32 with checkpoint = true }
          ~shard_optimizer:true
          ~online_loss:false
          ~data
      in
      let show initialization =
        let expected =
          run ~seed ~start:0 initialization ~f:(fun trainer ->
            let before = rounded (trainer.validation_loss ()) in
            let after = train trainer ~updates:8 in
            print_s [%message (before : float) (after : float)];
            trainer.save ~path;
            train trainer ~updates:2)
        in
        let ~step, ~seed, ~state = Step.load_exn ~recipe ~scan:true ~path in
        let resumed = run ~seed ~start:step (Host state) ~f:(train ~updates:2) in
        print_s [%message (step : int) (expected : float) (resumed : float)]
      in
      show (Host initial);
      [%expect
        {|
        ((before 4.1512) (after 3.7191))
        ((step 8) (expected 3.579) (resumed 3.579))
        |}];
      show (On_device { scan = true });
      [%expect
        {|
        ((before 4.1321) (after 3.725))
        ((step 8) (expected 3.5756) (resumed 3.5756))
        |}]))
;;

let%expect_test "compiled updates agree with eager Adam on the global batch" =
  let module Adam =
    Fox_optim.Make_with_betas
      (Clover_model)
      (struct
        let beta1 = 0.9
        let beta2 = 0.95
      end)
  in
  let recipe = Recipe.create ~micro_batch_size:2 Tiny in
  let config = recipe.config in
  let execution = Clover_model.Execution.float32 in
  let seed = 42 in
  let data = Climbmix.synthetic ~vocabulary:config.vocabulary in
  let initial = Step.initial ~recipe ~seed ~scan:false in
  let samples =
    Nonempty_list.map [ 0; 1 ] ~f:(fun replica ->
      Climbmix.sampler
        data
        ~split:`Train
        ~context:config.context
        ~replica
        ~seed:654356
        ~skip:0)
  in
  let eager ~step state =
    let windows =
      Nonempty_list.map samples ~f:(fun draw -> draw ~batch_size:(recipe.batch_size / 2))
      |> Value.concat ~dim:0
    in
    let ~ids, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
    let key = Fox_random.device_key (Fox_random.key seed) in
    let%fox loss (params : Clover_model.t) : (Value.t[@shape []]) =
      let logits = (Clover_model.forward ~config ~execution [@fox]) ~key params ids in
      (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits
    in
    let ~value, ~gradient = (Fox.grad_and_value loss [@fox]) (Adam.State.params state) in
    let learning_rate =
      Value.of_float ~type_:Float32 (Recipe.learning_rate recipe ~step)
    in
    let corrections = Adam.corrections ~type_:Float32 ~step () in
    let update = Adam.adamw ~eps:1e-6 ~weight_decay:0. () in
    let next = (update [@fox]) ~learning_rate ~corrections ~gradients:gradient state in
    ~next, ~loss:(rounded (Value.to_float_exn value))
  in
  with_cpus ~count:2 ~f:(fun client ->
    Step.with_trainer
      ~client
      ~recipe
      ~execution
      ~shard_optimizer:true
      ~online_loss:false
      ~data
      ~seed
      ~start:0
      (Step.Host initial)
      ~f:(fun trainer ->
        let check ~step state =
          let ~next, ~loss = eval ~f:(fun () -> eager ~step state) in
          let compiled = rounded (trainer.train_step ()) in
          print_s [%message (step : int) ~eager:(loss : float) (compiled : float)];
          next
        in
        let initial = Step.State.tree_of_t initial |> Adam.State.t_of_tree in
        let next = check ~step:1 initial in
        [%expect {| ((step 1) (eager 4.1633) (compiled 4.1633)) |}];
        let next = check ~step:2 next in
        [%expect {| ((step 2) (eager 4.1723) (compiled 4.1723)) |}];
        with_checkpoint ~f:(fun path ->
          trainer.save ~path;
          let ~step:_, ~seed:_, ~state = Step.load_exn ~recipe ~scan:false ~path in
          let weights_and_moments_match =
            List.for_all2_exn
              (Value_tree.flatten (Adam.State.tree_of_t next))
              (Value_tree.flatten (Step.State.tree_of_t state))
              ~f:(fun x y ->
                Tensor.allclose (Value.to_tensor_exn x) (Value.to_tensor_exn y))
          in
          print_s [%message (weights_and_moments_match : bool)];
          [%expect {| (weights_and_moments_match true) |}])))
;;

let%expect_test "an early exit releases the updated state" =
  let open Expect_test_helpers_core in
  with_cpus ~count:2 ~f:(fun client ->
    let recipe = Recipe.create ~micro_batch_size:2 Tiny in
    let data = Climbmix.synthetic ~vocabulary:recipe.config.vocabulary in
    let trainer =
      With_return.with_return (fun exit ->
        Step.with_trainer
          ~client
          ~recipe
          ~execution:Clover_model.Execution.float32
          ~shard_optimizer:true
          ~online_loss:false
          ~data
          ~seed:42
          ~start:0
          (Step.On_device { scan = true })
          ~f:(fun trainer ->
            ignore (trainer.train_step () : float);
            exit.return trainer))
    in
    require_does_raise (fun () -> ignore (trainer.validation_loss () : float));
    [%expect {| (Invalid_argument "Fox: device value has been released") |}])
;;
