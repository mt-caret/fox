open! Core
open! Ox
open! Fox_core
open! Nano_model
open! Nano_step

let leaves state = Value_tree.flatten (State.tree_of_t state)

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let read_loss loss =
  Exn.protect
    ~finally:(fun () -> Fox_jit.release loss)
    ~f:(fun () ->
      let value = Value.to_float_exn loss in
      if not (Float.is_finite value) then failwith "Non-finite cross entropy";
      value)
;;

let train
  ~cuda
  ~bf16
  ~steps
  ~batch_size
  ~microbatches
  ~eval_iters
  ~eval_interval
  ~seed
  ~checkpoint
  ~resume
  ~eval_only
  =
  if List.exists
       [ steps; batch_size; microbatches; eval_iters; eval_interval ]
       ~f:(fun x -> x <= 0)
  then invalid_arg "Step, batch and evaluation counts must be positive";
  if eval_only && Option.is_none resume then invalid_arg "-eval-only requires -resume";
  if eval_only && Option.is_some checkpoint
  then invalid_arg "-eval-only cannot save a checkpoint";
  let started = now () in
  let client =
    match cuda with
    | true -> Openxla.Client.gpu ()
    | false -> Openxla.Client.cpu ()
  in
  let data = Nano_data.load_shakespeare () in
  let config : Network.Config.t =
    { context = 256
    ; width = 384
    ; heads = 6
    ; layers = 6
    ; dropout = 0.2
    ; vocabulary = Nano_data.vocabulary data
    }
  in
  let params = Network.create ~config ~seed in
  let parameters =
    Network.tree_of_t params
    |> Value_tree.flatten
    |> List.sum (module Int) ~f:(fun x -> Tensor.length (Value.to_tensor_exn x))
  in
  let initial = init params in
  let ~step:start, ~seed, ~state =
    match resume with
    | None -> ~step:0, ~seed, ~state:initial
    | Some path -> Fox_checkpoint.load_exn (module State) ~path ~like:initial
  in
  let steps = if eval_only then start else steps in
  if start > steps then invalid_arg "-steps is earlier than the saved update";
  print_s
    [%message
      "nanoGPT"
        (config : Network.Config.t)
        (parameters : int)
        (seed : int)
        ~device:(Openxla.Client.device_kind client : string)
        (bf16 : bool)
        (batch_size : int)
        (microbatches : int)
        (start : int)
        (steps : int)
        (eval_interval : int)
        (eval_iters : int)];
  let state = ref (state |> Gpt.Device_state.upload (module State) ~client) in
  let evaluate = Fox.jit ~client ~dispatch:`Async (objective ~config ~bf16) in
  let batch = Nano_data.batch data ~context:config.context ~batch_size in
  let pending = Queue.create () in
  let submit loss ~f =
    Queue.enqueue pending loss;
    if Queue.length pending >= 2 then f (read_loss (Queue.dequeue_exn pending))
  in
  let drain ~f =
    while not (Queue.is_empty pending) do
      f (read_loss (Queue.dequeue_exn pending))
    done
  in
  let estimate split ~round =
    let total = ref 0. in
    let add loss = total := !total +. loss in
    for i = 0 to eval_iters - 1 do
      let windows = batch ~seed:(seed + 2) ~split ~step:((round * eval_iters) + i) in
      submit (evaluate ?key:None (State.params !state) windows) ~f:add
    done;
    drain ~f:add;
    !total /. Float.of_int eval_iters
  in
  let training_s = ref 0. in
  let best = ref Float.infinity in
  let validate ~step =
    let round = Int.round_up step ~to_multiple_of:eval_interval / eval_interval in
    let train = estimate `Train ~round in
    let validation = estimate `Validation ~round in
    let elapsed = now () -. started in
    printf
      "validation step=%d train=%.8f val=%.8f elapsed_s=%.6f training_s=%.6f\n%!"
      step
      train
      validation
      elapsed
      !training_s;
    if Float.(validation < !best)
    then (
      best := validation;
      if step > start
      then
        Option.iter checkpoint ~f:(fun path ->
          Fox_checkpoint.save (module State) ~path ~step ~seed !state))
  in
  Exn.protect
    ~finally:(fun () ->
      Queue.iter pending ~f:Fox_jit.release;
      List.iter (leaves !state) ~f:Fox_jit.release)
    ~f:(fun () ->
      validate ~step:start;
      let origin = ref (now ()) in
      if start < steps
      then
        with_update
          ~client
          ~config
          ~bf16
          ~microbatches
          ~seed
          ~batch:(batch ~seed ~split:`Train)
          ~initial:!state
          ~f:(fun ~update ->
            let last = ref 0. in
            let record loss = last := loss in
            for step = start + 1 to steps do
              let ~state:next, ~loss = update !state ~step in
              state := next;
              submit loss ~f:record;
              let report = step % eval_interval = 0 || step = steps in
              if step = start + 1 || step % 50 = 0 || report
              then (
                drain ~f:record;
                training_s := !training_s +. now () -. !origin;
                printf
                  "update step=%d loss=%.6f training_s=%.6f\n%!"
                  step
                  !last
                  !training_s;
                if report then validate ~step;
                origin := now ())
            done)
          ();
      printf "best_validation=%.8f elapsed_s=%.6f\n%!" !best (now () -. started))
;;

let command =
  Command.basic
    ~summary:"Train nanoGPT on Tiny Shakespeare"
    (let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use GPU 0"
     and float32 = flag "-float32" no_arg ~doc:" Use Float32 products"
     and steps =
       flag
         "-steps"
         (optional_with_default 5000 int)
         ~doc:"N Stop after N updates of the 5000-step schedule"
     and batch_size =
       flag "-batch-size" (optional_with_default 64 int) ~doc:"N Windows per batch"
     and microbatches =
       flag
         "-gradient-accumulation-steps"
         (optional_with_default 1 int)
         ~doc:"N Microbatches per optimizer update"
     and eval_interval =
       flag
         "-eval-interval"
         (optional_with_default 250 int)
         ~doc:"N Steps between evaluations"
     and eval_iters =
       flag "-eval-iters" (optional_with_default 200 int) ~doc:"N Batches per split"
     and seed =
       flag
         "-seed"
         (optional_with_default 1337 int)
         ~doc:"N Initialization and sampling seed"
     and resume =
       flag
         "-resume"
         (optional string)
         ~doc:"PATH Restore parameters, moments, step and seed"
     and eval_only =
       flag "-eval-only" no_arg ~doc:" Evaluate a restored checkpoint without training"
     and checkpoint = flag "-checkpoint" (optional string) ~doc:"PATH Save best state" in
     fun () ->
       train
         ~cuda
         ~bf16:(not float32)
         ~steps
         ~batch_size
         ~microbatches
         ~eval_iters
         ~eval_interval
         ~seed
         ~checkpoint
         ~resume
         ~eval_only)
;;

let () = Command_unix.run command
