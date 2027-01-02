open! Core
open! Ox
open! Fox_core
module Pytorch = Fox_torch.Pytorch
module Opt = Fox_optim.Make (Gpt.Model)
module State = Opt.State

let now = Or_error.ok_exn Core_unix.Clock.gettime
let ms ~start ~stop = Int63.(to_float (stop - start)) /. 1e6

let median arr =
  let a = Array.copy arr in
  Array.sort a ~compare:Float.compare;
  let n = Array.length a in
  (a.((n - 1) / 2) +. a.(n / 2)) /. 2.
;;

let%fox matmul_op
  ~(precision : (Matmul_precision.t[@static]))
  (a : (Value.t[@shape [ m; k ]]))
  (b : (Value.t[@shape [ k; n ]]))
  : (Value.t[@shape [ m; n ]])
  =
  Value.matmul ~precision a b
;;

let torch_backend = function
  | `Torch_cpu -> ~device:Torch.Device.Cpu, ~framework:"fox-torch-cpu", ~sync:Fn.ignore
  | `Torch_mps ->
    ~device:Torch.Device.Mps, ~framework:"fox-torch-mps", ~sync:Torch.Mps.synchronize
;;

let bench_gemm ~backend ~size ~dtype ~precision ~warmup ~iters =
  let a_host =
    Fox_random.normal ~type_:Float32 ~std:1.0 ~dims:[: size; size :] (Fox_random.key 1)
  in
  let b_host =
    Fox_random.normal ~type_:Float32 ~std:1.0 ~dims:[: size; size :] (Fox_random.key 2)
  in
  let a_host, b_host =
    match dtype with
    | `F32 -> a_host, b_host
    | `Bf16 ->
      ( eval ~f:(fun () -> Value.cast a_host Bfloat16)
      , eval ~f:(fun () -> Value.cast b_host Bfloat16) )
  in
  let flops = 2. *. Float.of_int size *. Float.of_int size *. Float.of_int size in
  let report ~framework ~device ~med_ms ~queued_ms ~checksum =
    let tflops ms = flops /. (ms *. 1e-3) /. 1e12 in
    printf
      {|{"framework":"%s","device":"%s","size":%d,"dtype":"%s","median_ms":%.4f,"tflops":%.3f,"queued_ms":%.4f,"queued_tflops":%.3f,"checksum":%.6f}|}
      framework
      device
      size
      (match dtype with
       | `F32 -> "f32"
       | `Bf16 -> "bf16")
      med_ms
      (tflops med_ms)
      queued_ms
      (tflops queued_ms)
      checksum;
    printf "\n%!"
  in
  match backend with
  | (`Xla_cpu | `Xla_metal) as kind ->
    let client =
      match kind with
      | `Xla_cpu -> Openxla.Client.cpu ()
      | `Xla_metal -> Openxla.Client.metal ()
    in
    let a = Fox_jit.device_put ~client a_host in
    let b = Fox_jit.device_put ~client b_host in
    Fox_jit.block_until_ready a;
    Fox_jit.block_until_ready b;
    let f_block = Fox.jit ~client ~dispatch:`Blocking (matmul_op ~precision) in
    let f_async = Fox.jit ~client ~dispatch:`Async (matmul_op ~precision) in
    for _ = 1 to warmup do
      let c = f_block a b in
      Fox_jit.release c
    done;
    let times =
      Array.init iters ~f:(fun _ ->
        let t0 = now Monotonic in
        let c = f_block a b in
        let t1 = now Monotonic in
        Fox_jit.release c;
        ms ~start:t0 ~stop:t1)
    in
    (* Each jit has its own compilation cache. Wait for the asynchronous warmup before
       starting the queued timer. *)
    for _ = 1 to warmup do
      let c = f_async a b in
      Exn.protect
        ~f:(fun () -> Fox_jit.block_until_ready c)
        ~finally:(fun () -> Fox_jit.release c)
    done;
    let t0 = now Monotonic in
    let last = ref None in
    for _ = 1 to iters do
      Option.iter !last ~f:Fox_jit.release;
      last := Some (f_async a b)
    done;
    let last_v = Option.value_exn !last in
    Fox_jit.block_until_ready last_v;
    let queued_ms = ms ~start:t0 ~stop:(now Monotonic) /. Float.of_int iters in
    let checksum =
      let t =
        eval ~f:(fun () -> Value.cast last_v Float32) |> Value.to_typed_tensor_exn Float32
      in
      Tensor.Typed.get t [: 0; 0 :] |> Float32.to_float
    in
    Fox_jit.release last_v;
    Fox_jit.release a;
    Fox_jit.release b;
    report
      ~framework:("fox-xla-" ^ Openxla.Client.platform_name client)
      ~device:(Openxla.Client.device_kind client)
      ~med_ms:(median times)
      ~queued_ms
      ~checksum
  | (`Torch_cpu | `Torch_mps) as kind ->
    let ~device, ~framework, ~sync = torch_backend kind in
    let a = Pytorch.device_put ~device a_host in
    let b = Pytorch.device_put ~device b_host in
    sync ();
    let run () =
      Pytorch.handle_on_device ~device ~f:(fun () -> (matmul_op ~precision [@fox]) a b)
    in
    for _ = 1 to warmup do
      ignore (run () : Value.t);
      sync ()
    done;
    let times =
      Array.init iters ~f:(fun _ ->
        let t0 = now Monotonic in
        ignore (run () : Value.t);
        sync ();
        ms ~start:t0 ~stop:(now Monotonic))
    in
    let t0 = now Monotonic in
    let last = ref (run ()) in
    for _ = 2 to iters do
      last := run ()
    done;
    sync ();
    let queued_ms = ms ~start:t0 ~stop:(now Monotonic) /. Float.of_int iters in
    let checksum =
      let t =
        eval ~f:(fun () -> Value.cast !last Float32) |> Value.to_typed_tensor_exn Float32
      in
      Tensor.Typed.get t [: 0; 0 :] |> Float32.to_float
    in
    report
      ~framework
      ~device:(Sexp.to_string [%sexp (device : Torch.Device.t)])
      ~med_ms:(median times)
      ~queued_ms
      ~checksum
  | `Raw_torch_mps ->
    let device = Torch.Device.Mps in
    let a =
      Value.to_tensor_exn a_host |> Pytorch.of_tensor |> Torch.Tensor.to_device ~device
    in
    let b =
      Value.to_tensor_exn b_host |> Pytorch.of_tensor |> Torch.Tensor.to_device ~device
    in
    Torch.Mps.synchronize ();
    for _ = 1 to warmup do
      ignore (Torch.Tensor.matmul a b : Torch.Tensor.t);
      Torch.Mps.synchronize ()
    done;
    let times =
      Array.init iters ~f:(fun _ ->
        let t0 = now Monotonic in
        ignore (Torch.Tensor.matmul a b : Torch.Tensor.t);
        Torch.Mps.synchronize ();
        ms ~start:t0 ~stop:(now Monotonic))
    in
    let t0 = now Monotonic in
    let last = ref (Torch.Tensor.matmul a b) in
    for _ = 2 to iters do
      last := Torch.Tensor.matmul a b
    done;
    Torch.Mps.synchronize ();
    let queued_ms = ms ~start:t0 ~stop:(now Monotonic) /. Float.of_int iters in
    let checksum =
      Torch.Tensor.to_device !last ~device:Cpu
      |> Torch.Tensor.to_type ~type_:Torch_core.Kind.(T Float)
      |> fun t -> Torch.Tensor.get_float2 t 0 0
    in
    report
      ~framework:"ocaml-torch-mps"
      ~device:"Mps"
      ~med_ms:(median times)
      ~queued_ms
      ~checksum
;;

let state_spec = Fox.Spec.tree (module State)

let%fox gpt_step
  ~(bf16 : (bool[@static]))
  ((~params:weights, ..) as state : (State.t[@fox.spec state_spec]))
  ~(windows : (Value.t[@shape [ batch; 65 ]]))
  ~(dropout_key : (Value.t[@shape []]))
  ~(learning_rate : (Value.t[@shape []]))
  ~(first_moment : (Value.t[@shape []]))
  ~(second_moment : (Value.t[@shape []]))
  : state:(State.t[@fox.spec state_spec]) * loss:(Value.t[@shape []])
  =
  let ~ids, ~targets = (Gpt.Gpt_inputs.tokens [@fox]) windows in
  let mask : (Value.t[@shape [ batch; 64; 384 ]]) =
    (Fox_random.dropout_mask_from_key
       ~rate:Gpt.Model.dropout
       ~dims:(Iarray.append (Value.dims ids) [: Gpt.Model.width :]) [@fox])
      dropout_key
  in
  let%fox loss (weights : Gpt.Model.t) : (Value.t[@shape []]) =
    (Fox_loss.Sparse.cross_entropy () [@fox])
      ~targets
      ((Gpt.Model.forward ~precision:`Highest ~bf16 () [@fox]) ~mask weights ids)
  in
  let ~value:loss, ~gradient:gradients = (Fox.grad_and_value loss [@fox]) weights in
  let gradients = (Opt.clip_by_global_norm ~max_norm:1. [@fox]) gradients in
  let corrections = ~first_moment, ~second_moment in
  let state =
    (Opt.adamw ~weight_decay:0.1 () [@fox]) ~learning_rate ~corrections ~gradients state
  in
  ~state, ~loss
;;

let bench_gpt_torch ~backend ~bf16 ~steps ~warmup =
  let ~device, ~framework, ~sync = torch_backend backend in
  let corpus = Gpt.Corpus.load () in
  let vocabulary = Array.length corpus.chars in
  let seed = 42 in
  let initial = Gpt.Model.create ~vocabulary ~seed |> Opt.init in
  let state =
    ref
      (State.tree_of_t initial
       |> Value_tree.map ~f:(Pytorch.device_put ~device)
       |> State.t_of_tree)
  in
  sync ();
  let updates = ref [] in
  let losses = ref [] in
  let wall_start = ref Int63.zero in
  for i = 0 to steps - 1 do
    if i = warmup then wall_start := now Monotonic;
    let step = i + 1 in
    let windows = Gpt.Corpus.train corpus ~step ~seed |> Pytorch.device_put ~device in
    let dropout_key =
      Fox_random.fold_in (Fox_random.key (seed + 1)) step
      |> Fox_random.device_key
      |> Pytorch.device_put ~device
    in
    let learning_rate =
      Value.of_float ~type_:Float32 0.0003 |> Pytorch.device_put ~device
    in
    let ~first_moment, ~second_moment = Opt.corrections ~type_:Float32 ~step () in
    let first_moment = Pytorch.device_put ~device first_moment in
    let second_moment = Pytorch.device_put ~device second_moment in
    sync ();
    let t0 = now Monotonic in
    let ~state:next, ~loss =
      Pytorch.handle_on_device ~device ~f:(fun () ->
        (gpt_step ~bf16 [@fox])
          !state
          ~windows
          ~dropout_key
          ~learning_rate
          ~first_moment
          ~second_moment)
    in
    sync ();
    let dt = ms ~start:t0 ~stop:(now Monotonic) in
    let loss_f = Value.to_float_exn loss in
    state := next;
    if i >= warmup then updates := dt :: !updates;
    losses := loss_f :: !losses
  done;
  let wall_s = ms ~start:!wall_start ~stop:(now Monotonic) /. 1000. in
  let med_ms = median (Array.of_list !updates) in
  let n = steps - warmup in
  let tokens = Float.of_int (Gpt.Corpus.batch_size * Gpt.Model.context) in
  let losses_fwd = List.rev !losses in
  printf
    {|{"backend":"%s","bf16":%b,"steps":%d,"warmup":%d,"median_update_ms":%.4f,"update_tokens_per_second":%.2f,"end_to_end_seconds":%.4f,"end_to_end_tokens_per_second":%.2f,"first_loss":%.6f,"final_loss":%.6f}|}
    framework
    bf16
    steps
    warmup
    med_ms
    (tokens *. 1000. /. med_ms)
    wall_s
    (tokens *. Float.of_int n /. wall_s)
    (List.hd_exn losses_fwd)
    (List.last_exn losses_fwd);
  printf "\n%!"
;;

let gemm_cmd =
  Command.basic ~summary:"GEMM benchmark"
  @@
  let%map_open.Command backend =
    flag
      "-backend"
      (required
         (Arg_type.create (function
           | "xla-cpu" -> `Xla_cpu
           | "xla-metal" -> `Xla_metal
           | "torch-cpu" -> `Torch_cpu
           | "torch-mps" -> `Torch_mps
           | "raw-torch-mps" -> `Raw_torch_mps
           | s -> invalid_arg ("Unknown backend: " ^ s))))
      ~doc:"BACKEND xla-cpu|xla-metal|torch-cpu|torch-mps|raw-torch-mps"
  and size = flag "-size" (optional_with_default 2048 int) ~doc:"N Matrix dimension"
  and dtype =
    flag
      "-dtype"
      (optional_with_default
         `F32
         (Arg_type.create (function
           | "f32" -> `F32
           | "bf16" -> `Bf16
           | s -> invalid_arg ("Unknown dtype: " ^ s))))
      ~doc:"DTYPE f32|bf16"
  and precision =
    flag
      "-precision"
      (optional_with_default
         `Highest
         (Arg_type.create (function
           | "default" -> `Default
           | "high" -> `High
           | "highest" -> `Highest
           | s -> invalid_arg ("Unknown precision: " ^ s))))
      ~doc:"PREC default|high|highest"
  and warmup = flag "-warmup" (optional_with_default 10 int) ~doc:"N Warmup iters"
  and iters = flag "-iters" (optional_with_default 50 int) ~doc:"N Timed iters" in
  fun () -> bench_gemm ~backend ~size ~dtype ~precision ~warmup ~iters
;;

let gpt_torch_cmd =
  Command.basic ~summary:"GPT training benchmark on Fox Torch backend"
  @@
  let%map_open.Command mps = flag "-mps" no_arg ~doc:" Run on Apple MPS"
  and bf16 = flag "-bf16" no_arg ~doc:" Use BF16 block linear projections"
  and steps = flag "-steps" (optional_with_default 50 int) ~doc:"N Total steps"
  and warmup = flag "-warmup" (optional_with_default 5 int) ~doc:"N Warmup steps" in
  fun () ->
    let backend = if mps then `Torch_mps else `Torch_cpu in
    bench_gpt_torch ~backend ~bf16 ~steps ~warmup
;;

let () =
  Command_unix.run
    (Command.group
       ~summary:"Apple Silicon Metal / MPS benchmarks for Fox"
       [ "gemm", gemm_cmd; "gpt-torch", gpt_torch_cmd ])
;;
