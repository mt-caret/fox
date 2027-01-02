open! Core
open! Ox
open! Async
open! Fox_core
open! Nano_model
open! Nano_step

(* One small, fixed model keeps the example focused on the training loop. The checkpoint
   contains the model and both moments, the seed and the next data index. *)
let config : Network.Config.t =
  { context = 32
  ; width = 64
  ; heads = 2
  ; layers = 2
  ; vocabulary = 256
  ; dropout = 0.2
  ; fused_attention = false
  ; fused_layer_norm = false
  ; bf16_residual = false
  ; tanh_gelu = false
  ; online_loss = false
  }
;;

let prepare ~file ~resume =
  let payload = Fox_data.map_file_exn ~format:Uint16_le file in
  let seed = 1337 in
  let initial = init (Network.create ~config ~seed) in
  let ~step, ~seed, ~state =
    match resume with
    | None -> ~step:0, ~seed, ~state:initial
    | Some path -> Fox_checkpoint.load_exn (module State) ~path ~like:initial
  in
  let data =
    Fox_data.create_exn
      ~batch_size:4
      ~context:config.context
      ~vocabulary:config.vocabulary
      ~order:(Random { seed })
      ~split:`Train
      [: payload :]
  in
  ~step, ~seed, ~state, ~data
;;

let release states =
  Iarray.iter states ~f:(fun state ->
    State.tree_of_t state |> Value_tree.flatten |> List.iter ~f:Fox_jit.release)
;;

let train ~file ~steps ~checkpoint ~every ~resume ~cuda =
  if steps < 1 || steps > Preset.steps Shakespeare || every < 1
  then invalid_arg "Expected 1 to 5000 steps and a positive checkpoint interval";
  let%bind ~step:start, ~seed, ~state, ~data =
    In_thread.run (fun () -> prepare ~file ~resume)
  in
  if start >= steps then invalid_arg "Choose a target step beyond the restored step";
  let client =
    match cuda with
    | true -> Openxla.Client.gpu ~preallocate:false ()
    | false -> Openxla.Client.cpu ()
  in
  (* The reader checks every ID against [config.vocabulary] before dispatch. *)
  let update =
    make_update
      ~check_indices:false
      ~preset:Shakespeare
      ~client
      ~config
      ~bf16:cuda
      ~seed
      ()
  in
  let current = ref (State.upload ~client ~shard_optimizer:false state) in
  let writer = Lazy.force Writer.stdout in
  let pending = ref None in
  let saving = ref (Deferred.Or_error.return ()) in
  let report = function
    | None -> return ()
    | Some (~step, ~loss) ->
      let%bind tensor = Deferred.Or_error.ok_exn loss in
      let loss = Float32.to_float (Tensor.item_exn Float32 tensor) in
      if not (Float.is_finite loss) then raise_s [%message "Non-finite loss" (step : int)];
      Writer.writef writer "{\"step\":%d,\"loss\":%.9g}\n" step loss;
      Writer.flushed writer
  in
  let flush () =
    let last = !pending in
    pending := None;
    report last
  in
  let submit { Fox_data.windows; step = _; next_step = step } =
    let ~state, ~loss = update !current ~step ~batch:(fun ~replica:_ -> windows) in
    current := state;
    (* The reader numbers windows from zero. [next_step] is also the one-based optimizer
       step just submitted. Queue its loss before draining the prior one. *)
    let previous = !pending in
    let loss =
      Exn.protect
        ~finally:(fun () -> Fox_jit.release loss)
        ~f:(fun () -> Fox_async.to_tensor loss)
    in
    pending := Some (~step, ~loss);
    let%bind () = report previous in
    let%map () =
      match checkpoint with
      | Some path when step = steps || step % every = 0 ->
        let%bind () = flush () in
        let%map () = Deferred.Or_error.ok_exn !saving in
        (* Capture only a completed update. The next update may donate these buffers
           immediately, even while the background writer is running. *)
        saving := Fox_async.Checkpoint.save (module State) ~path ~step ~seed state.:(0)
      | Some _ | None -> return ()
    in
    Ok `Continue
  in
  Monitor.protect
    ~finally:(fun () ->
      release !current;
      let%bind () =
        match !pending with
        | None -> return ()
        | Some (~step:_, ~loss) -> Deferred.ignore_m loss
      in
      Deferred.ignore_m !saving)
    (fun () ->
      let max_bytes = 2 * Fox_data.batch_bytes data in
      let%bind completion =
        Fox_async.Data.iter data ~start ~until:steps ~max_bytes ~f:submit
      in
      ignore (Or_error.ok_exn completion.status : [ `Stopped | `Finished ]);
      let%bind () = flush () in
      let%map () = Deferred.Or_error.ok_exn !saving in
      Log.Global.info_s
        [%message "Training complete" (completion : Fox_async.Data.completion)])
;;

let command =
  Command.async
    ~summary:"Train a small byte-level nanoGPT from a mapped uint16 token stream"
    (let%map_open.Command file = anon ("TOKENS" %: string)
     and steps = flag "-steps" (optional_with_default 50 int) ~doc:"N Final update number"
     and checkpoint =
       flag "-checkpoint" (optional string) ~doc:"FILE Save model and cursor"
     and every =
       flag "-every" (optional_with_default 25 int) ~doc:"N Save every N updates"
     and resume =
       flag "-resume" (optional string) ~doc:"FILE Restore a previous checkpoint"
     and cuda = flag "-cuda" no_arg ~doc:" Use CUDA and BF16 projections" in
     fun () -> train ~file ~steps ~checkpoint ~every ~resume ~cuda)
;;

let () = Command_unix.run command
