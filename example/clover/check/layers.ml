open! Core
open! Ox
open! Fox_core
open! Clover_model

module Mode = struct
  type t =
    | Unrolled
    | Scan
    | Remat
  [@@deriving enumerate, sexp]
end

let timed ~f =
  let time = Or_error.ok_exn Core_unix.Clock.gettime in
  let start = time Monotonic in
  let result = f () in
  let seconds = Int63.to_float Int63.(time Monotonic - start) /. 1e9 in
  ~result, ~seconds
;;

(* Measure graph construction, lowering plus compilation, and one host-to-host call
   separately. Arguments are already stacked before tracing begins. *)
let measure ~client ~cuda ~(config : Config.t) ~params mode =
  let execution : Execution.t =
    { precision = (if cuda then Bfloat16 else Float32)
    ; fused_attention = cuda
    ; checkpoint =
        (match mode with
         | Mode.Remat -> true
         | Scan | Unrolled -> false)
    }
  in
  let params =
    match mode with
    | Unrolled -> params
    | Scan | Remat -> stack params
  in
  let tokens start =
    let n = config.context in
    Tensor.indices (Iarray.init (2 * n) ~f:(fun i -> (start + i) % config.vocabulary))
    |> Tensor.reshape ~dims:[: 2; n :]
    |> Value.of_tensor
  in
  let ids = tokens 0 in
  let targets = tokens 1 in
  let key = Fox_random.device_key (Fox_random.key 7) in
  let%fox loss (params : Clover_model.t) : (Value.t[@shape []]) =
    let ~logits, ~auxiliary =
      (Clover_model.For_testing.with_readout ~config ~execution [@fox]) ~key params ids
    in
    let loss = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
    Value.add loss (Value.scale auxiliary 0.01)
  in
  let both = Fox.grad_and_value loss in
  let tree = tree_of_t params in
  let in_tree_def = Value_tree.to_def tree in
  let ~result:expr, ~seconds:trace_s =
    timed ~f:(fun () -> Fox.Fn.trace both ~in_tree_def)
  in
  let ~result:compiled, ~seconds:compile_s =
    timed ~f:(fun () -> Fox_jit.xla_callable ~client expr)
  in
  let run = Staged.unstage compiled in
  let args = Value_tree.flatten tree |> List.map ~f:Value.to_tensor_exn in
  let consts = Map.data expr.consts |> List.map ~f:Value.to_tensor_exn in
  let ~result, ~seconds:call_s = timed ~f:(fun () -> run args consts) in
  let ~value, ~gradient =
    Nonempty_list.to_list result
    |> List.map ~f:Value.of_tensor
    |> Value_tree.unflatten ~def:expr.out_tree_def
    |> Fox.Spec.t_of_tree (Fox.Fn.output both)
  in
  let bodies =
    List.map expr.regions ~f:(fun r ->
      match r.body with
      | Scan { body; reverse = _; steps = _; carry = _; items = _ } ->
        List.length body.equations
      | Cond _ -> failwith "unexpected branch in CloverLM")
  in
  let loss = Value.to_float_exn value in
  if not (Float.is_finite loss) then invalid_arg "nonfinite loss";
  print_s
    [%message
      (mode : Mode.t)
        ~layers:(config.layers : int)
        ~parameters:(List.length expr.parameters : int)
        ~outer_equations:(List.length expr.equations : int)
        (bodies : int list)
        (trace_s : float)
        (compile_s : float)
        (call_s : float)
        (loss : float)];
  ~loss, ~gradient
;;

let compare ~reference:(~loss:expected, ~gradient:baseline) ~actual:(~loss, ~gradient) =
  let leaves x = tree_of_t (stack x) |> Value_tree.flatten in
  let max_gradient_error = ref 0. in
  List.iter2_exn (leaves baseline) (leaves gradient) ~f:(fun a b ->
    let floats = Value.to_typed_tensor_exn Float32 in
    Tensor.Typed.F32.map2 (floats a) (floats b) ~f:F32.sub
    |> Tensor.Typed.F32.iter ~f:(fun x ->
      let difference = Float.abs (Float32.to_float (F32.box x)) in
      if not (Float.is_finite difference) then invalid_arg "nonfinite gradient";
      max_gradient_error := Float.max !max_gradient_error difference));
  let loss_error = Float.abs (loss -. expected) in
  print_s
    [%message (loss_error : float) ~max_gradient_error:(!max_gradient_error : float)]
;;

let command =
  Command.basic
    ~summary:"Trace, compile and evaluate CloverLM loss and gradients"
    (let%map_open.Command layers = flag "-layers" (required int) ~doc:"N Depth"
     and cuda = flag "-cuda" no_arg ~doc:" Use the Bfloat16 probe with fused attention"
     and memory_fraction =
       flag "-memory-fraction" (optional float) ~doc:"FRACTION Limit GPU allocation"
     and mode =
       flag
         "-mode"
         (optional (Arg_type.enumerated_sexpable ~case_sensitive:false (module Mode)))
         ~doc:"MODE Run one case in isolation (default compares all)"
     in
     fun () ->
       let base = if cuda then Config.probe else Config.tiny in
       let config = { base with layers } in
       let params = create ~config ~seed:42 in
       let client =
         if cuda
         then Openxla.Client.gpus ~devices:[: 0 :] ?memory_fraction ()
         else Openxla.Client.cpu ()
       in
       Exn.protect
         ~finally:(fun () -> Openxla.Client.shutdown client)
         ~f:(fun () ->
           let measure = measure ~client ~cuda ~config ~params in
           match mode with
           | Some mode -> ignore (measure mode : loss:float * gradient:Clover_model.t)
           | None ->
             let reference = measure Unrolled in
             compare ~reference ~actual:(measure Scan);
             compare ~reference ~actual:(measure Remat)))
;;

let () = Command_unix.run command
