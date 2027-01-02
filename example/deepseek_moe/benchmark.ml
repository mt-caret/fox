open! Core
open! Ox
open! Fox_core
open! Deepseek_moe

(* Both routes see the same parameters, input and top-k. The dense baseline evaluates
   every expert and masks the results afterwards. *)
module Routed = struct
  type t =
    { router : Value.t [@shape [ width; experts ]]
    ; down : Value.t [@shape [ experts; middle; width ]]
    ; gate_up : Value.t [@shape [ experts; width; 2 * middle ]]
    ; x : Value.t [@shape [ batch; time; width ]]
    }
  [@@deriving fox]

  let create (c : Model.Config.t) ~x ~skewed =
    let weight id ~dims =
      Fox_random.normal ~type_:Float32 ~std:c.init_std ~dims (Fox_random.key id)
    in
    let e = c.routed_experts in
    let w = c.width in
    let h = c.expert_width in
    let router =
      match skewed with
      | false -> weight 1 ~dims:[: w; e :]
      | true -> Tensor.Typed.create Float32 ~dims:[: w; e :] 0.s |> Value.of_typed_tensor
    in
    { router
    ; down = weight 2 ~dims:[: e; h; w :]
    ; gate_up = weight 3 ~dims:[: e; w; 2 * h :]
    ; x
    }
  ;;

  let%fox dense
    ~(k : (int[@static]))
    ~(bf16 : (bool[@static]))
    ({ router; down; gate_up; x } : t)
    : output:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
    =
    let dims = Value.dims x in
    let tokens = dims.:(0) * dims.:(1) in
    let experts = (Value.dims router).:(1) in
    let middle = (Value.dims down).:(1) in
    let ~weights, ~indices, ~balance =
      (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight:router x
      |> (Fox_nn.Moe.top_k ~k [@fox])
    in
    let linear ~weight x =
      match bf16 with
      | false -> Value.matmul x weight
      | true ->
        Value.matmul (Value.cast x Bfloat16) (Value.cast weight Bfloat16)
        |> fun y -> Value.cast y Float32
    in
    let packed =
      Value.reshape x ~dims:[: tokens; dims.:(2) :] |> linear ~weight:gate_up
    in
    let gate = Value.slice packed ~dim:2 ~start:0 ~stop:middle in
    let up = Value.slice packed ~dim:2 ~start:middle ~stop:(2 * middle) in
    let all = (Fox_nn.swiglu [@fox]) ~gate ~up |> linear ~weight:down in
    let scale =
      Value.scatter_add_along_axis weights ~dim:2 ~indices ~size:experts
      |> Value.reshape ~dims:[: tokens; experts :]
      |> Value.transpose
      |> Value.reshape ~dims:[: experts; tokens; 1 :]
      |> Value.broadcast ~dims:(Value.dims all)
    in
    let output =
      Value.mul scale all |> Value.sum ~dims:(`Just [ 0 ]) |> Value.reshape ~dims
    in
    ~output, ~balance
  ;;
end

module Layer = struct
  type t =
    { block : Model.Sparse.t
    ; x : Value.t [@shape [ batch; time; width ]]
    }
  [@@deriving fox]
end

let%fox objective
  ~(output : (Value.t[@shape [ batch; time; width ]]))
  ~(balance : (Value.t[@shape []]))
  : (Value.t[@shape []])
  =
  let energy = Value.mean (Value.mul output output) in
  Value.add (Value.sqrt energy) (Value.scale balance 0.001)
;;

let%fox routed
  ~(dense : (bool[@static]))
  ~(k : (int[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Model.Routing.t[@static]))
  ({ router; down; gate_up; x } as params : Routed.t)
  : (Value.t[@shape []])
  =
  let ~output, ~balance =
    match dense with
    | true -> (Routed.dense ~k ~bf16 [@fox]) params
    | false -> (Model.routed ~k ~bf16 ~routing [@fox]) ~router ~down ~gate_up x
  in
  (objective [@fox]) ~output ~balance
;;

let%fox layer
  ~(config : (Model.Config.t[@static]))
  ~(bf16 : (bool[@static]))
  ~(routing : (Model.Routing.t[@static]))
  ({ block; x } : Layer.t)
  : (Value.t[@shape []])
  =
  let positions =
    Fox_nn.Rotary.create ~time:(Value.dims x).:(1) ~depth:(config.width / config.heads) ()
  in
  let ~output, ~balance =
    (Model.Sparse.forward ~config ~bf16 ~routing [@fox]) ~positions block x
  in
  (objective [@fox]) ~output ~balance
;;

let now () =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  Int63.to_float (time Monotonic) /. 1e9
;;

let median_ms ~iterations ~f =
  for _ = 1 to 3 do
    f ()
  done;
  let times =
    Array.init 7 ~f:(fun _ ->
      let start = now () in
      for _ = 1 to iterations do
        f ()
      done;
      (now () -. start) *. 1000. /. Float.of_int iterations)
  in
  Array.sort times ~compare:Float.compare;
  times.(3)
;;

let release (type a) (module A : Treeable.S with type t = a) x =
  Value_tree.flatten (A.tree_of_t x) |> List.iter ~f:Fox_jit.release
;;

let measure
  (type a)
  (module A : Treeable.S with type t = a)
  ~name
  ~client
  ~iterations
  ~fn
  (input : a)
  =
  let transfers = Fox_jit.Transfers.create () in
  let forward = Fox.jit_uncurried ~client ~transfers fn in
  let backward = Fox.jit_uncurried ~client ~transfers (Fox.grad_and_value fn) in
  let release = release (module A) in
  let spec = Fox.Spec.tree (module A) in
  let%fox norm (x : (a[@fox.spec spec])) : (Value.t[@shape []]) =
    let squares =
      Value_tree.flatten (A.tree_of_t x)
      |> List.map ~f:(fun v -> Value.sum (Value.mul v v))
    in
    List.reduce_exn squares ~f:Value.add |> Value.sqrt
  in
  let ~loss, ~gradient_norm =
    let ~value, ~gradient = backward input in
    Exn.protect
      ~finally:(fun () ->
        Fox_jit.release value;
        release gradient)
      ~f:(fun () ->
        let norm = Fox.jit ~client ~result:`Host norm gradient in
        ~loss:(Value.to_float_exn value), ~gradient_norm:(Value.to_float_exn norm))
  in
  if not
       (Float.is_finite loss
        && Float.is_finite gradient_norm
        && Float.(gradient_norm > 0.))
  then
    raise_s [%message "Invalid benchmark output" (loss : float) (gradient_norm : float)];
  let run_forward () = Fox_jit.release (forward input) in
  run_forward ();
  let before = Fox_jit.Transfers.downloads transfers in
  run_forward ();
  let checks = Fox_jit.Transfers.downloads transfers - before in
  let fwd = median_ms ~iterations ~f:run_forward in
  let both =
    median_ms ~iterations ~f:(fun () ->
      let ~value, ~gradient = backward input in
      Fox_jit.release value;
      release gradient)
  in
  printf
    "%s loss=%.8g gradient_norm=%.8g forward_downloads=%d forward_ms=%.5f \
     forward_backward_ms=%.5f\n\
     %!"
    name
    loss
    gradient_norm
    checks
    fwd
    both;
  ~loss, ~gradient_norm
;;

let run
  ~cuda
  ~memory_fraction
  ~bf16
  ~fused_attention
  ~reference
  ~mode
  ~batch_size
  ~time
  ~block_size
  ~ragged
  ~iterations
  ~skewed
  =
  let config =
    match reference with
    | false -> Model.Config.tiny ~vocabulary:65
    | true -> Model.Config.deepseek_moe_16b
  in
  let config = { config with fused_attention } in
  let batch_size = Option.value batch_size ~default:(if reference then 1 else 128) in
  let time = Option.value time ~default:config.context in
  let routing =
    Model.Routing.of_flags
      ~cuda
      ~ragged
      ~block_size
      ~default:(if reference then 128 else 64)
  in
  let block_size = Model.Routing.block_size routing in
  if fused_attention && not (cuda && bf16 && time >= 2)
  then invalid_arg "-fused-attention requires -cuda, -bf16 and at least two tokens";
  if List.exists [ batch_size; time; block_size; iterations ] ~f:(fun n -> n <= 0)
     || time > config.context
  then invalid_arg "Expected positive counts and time within the configured context";
  (match mode with
   | (`Sparse | `Dense | `Compare) when fused_attention ->
     invalid_arg "-fused-attention requires -mode layer"
   | `Dense when ragged -> invalid_arg "-ragged requires a sparse path"
   | `Layer when skewed -> invalid_arg "-skewed applies only to isolated routed paths"
   | `Layer | `Sparse | `Dense | `Compare -> ());
  let client =
    match cuda, memory_fraction with
    | false, None -> Openxla.Client.cpu ()
    | false, Some _ -> invalid_arg "-memory-fraction requires -cuda"
    | true, None -> Openxla.Client.gpu ()
    | true, Some memory_fraction ->
      Openxla.Client.gpu ~memory_fraction ~preallocate:true ()
  in
  let k = config.experts_per_token in
  let tokens = batch_size * time in
  let experts = config.routed_experts in
  printf
    "%s batch=%d time=%d width=%d expert_width=%d k=%d experts=%d bf16=%b skewed=%b \
     ragged=%b fused_attention=%b\n\
     %!"
    (Openxla.Client.device_kind client)
    batch_size
    time
    config.width
    config.expert_width
    k
    experts
    bf16
    skewed
    ragged
    fused_attention;
  (match routing with
   | Ragged ->
     printf
       "dense_rows=%d sparse_rows=%d groups=%d sparse_weight_tiles_mib=0\n%!"
       (tokens * experts)
       (tokens * k)
       experts
   | Tiled block_size ->
     let blocks = ((tokens * k) + (experts * (block_size - 1))) / block_size in
     let elements = blocks * 3 * config.width * config.expert_width in
     let gathered = elements * if bf16 then 2 else 4 in
     printf
       "dense_rows=%d sparse_rows=%d tiles=%d rows_per_tile=%d \
        sparse_weight_tiles_mib=%.2f\n\
        %!"
       (tokens * experts)
       (blocks * block_size)
       blocks
       block_size
       (Float.of_int gathered /. 1048576.));
  let x =
    Fox_random.normal
      ~type_:Float32
      ~dims:[: batch_size; time; config.width :]
      (Fox_random.key 0)
  in
  match mode with
  | `Layer ->
    let input =
      { Layer.block = Model.Sparse.create config (Fox_random.key 1); x }
      |> Gpt.Device_state.upload (module Layer) ~client
    in
    Exn.protect
      ~finally:(fun () -> release (module Layer) input)
      ~f:(fun () ->
        let fn = layer ~config ~bf16 ~routing in
        ignore (measure (module Layer) ~name:"layer" ~client ~iterations ~fn input))
  | (`Compare | `Dense | `Sparse) as mode ->
    let input =
      Routed.create config ~x ~skewed |> Gpt.Device_state.upload (module Routed) ~client
    in
    let run ~dense =
      let name = if dense then "dense" else if ragged then "ragged" else "sparse" in
      let fn = routed ~dense ~k ~bf16 ~routing in
      measure (module Routed) ~name ~client ~iterations ~fn input
    in
    Exn.protect
      ~finally:(fun () -> release (module Routed) input)
      ~f:(fun () ->
        match mode with
        | `Dense -> ignore (run ~dense:true)
        | `Sparse -> ignore (run ~dense:false)
        | `Compare ->
          let ~loss:dense_loss, ~gradient_norm:dense_norm = run ~dense:true in
          let ~loss:sparse_loss, ~gradient_norm:sparse_norm = run ~dense:false in
          let check metric ~dense ~sparse =
            let tolerance = if bf16 then 0.03 else 0.001 in
            if Float.(abs (dense -. sparse) > tolerance *. max (abs dense) (abs sparse))
            then
              raise_s
                [%message
                  "Benchmark paths disagree"
                    (metric : string)
                    (dense : float)
                    (sparse : float)]
          in
          check "loss" ~dense:dense_loss ~sparse:sparse_loss;
          check "gradient norm" ~dense:dense_norm ~sparse:sparse_norm)
;;

let command =
  Command.basic
    ~summary:"Compare sparse and dense expert work or time one complete MoE layer"
  @@
  let%map_open.Command cuda = flag "-cuda" no_arg ~doc:" Use the first CUDA device"
  and memory_fraction =
    flag
      "-memory-fraction"
      (optional float)
      ~doc:"FRACTION Preallocate this fraction of CUDA memory"
  and bf16 = flag "-bf16" no_arg ~doc:" Use Bfloat16 projections"
  and reference = flag "-reference" no_arg ~doc:" Use DeepSeekMoE 16B layer dimensions"
  and mode =
    flag
      "-mode"
      (optional_with_default
         `Compare
         (Arg_type.create (function
           | "compare" -> `Compare
           | "sparse" -> `Sparse
           | "dense" -> `Dense
           | "layer" -> `Layer
           | _ -> invalid_arg "Expected compare, sparse, dense or layer")))
      ~doc:"MODE compare (default), sparse, dense or layer"
  and batch_size = flag "-batch-size" (optional int) ~doc:"N Sequences per call"
  and time = flag "-time" (optional int) ~doc:"N Tokens per sequence"
  and fused_attention =
    flag "-fused-attention" no_arg ~doc:" Use packed BF16 causal attention on CUDA"
  and ragged = flag "-ragged" no_arg ~doc:" Use unpadded CUDA grouped products"
  and block_size = flag "-block-size" (optional int) ~doc:"N Routed rows per matrix"
  and skewed = flag "-skewed" no_arg ~doc:" Route every token to the same experts"
  and iterations =
    flag "-iterations" (optional_with_default 10 int) ~doc:"N Calls per timed round"
  in
  fun () ->
    run
      ~cuda
      ~memory_fraction
      ~bf16
      ~fused_attention
      ~reference
      ~mode
      ~batch_size
      ~time
      ~block_size
      ~ragged
      ~iterations
      ~skewed
;;

let () = Command_unix.run command
