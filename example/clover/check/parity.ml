open! Core
open! Ox
open! Fox_core

(* Keep the optional PyTorch check independent of the format of Fox checkpoints. *)
let write name value =
  let dims = Value.dims value in
  let shape = Iarray.to_list dims |> List.map ~f:Int.to_string in
  let shape = String.concat ~sep:"," shape in
  print_string [%string "%{name} [%{shape}]"];
  Value.to_typed_tensor_exn Float32 value
  |> Tensor.Typed.iter ~f:(fun x ->
    let x = Float32.to_string x in
    print_string [%string " %{x}"]);
  print_endline ""
;;

let config : Clover_model.Config.t =
  { context = 5; vocabulary = 16; layers = 2; heads = 4; kv_heads = 2; depth = 4 }
;;

let write_model prefix model =
  let tree = Clover_model.tree_of_t model in
  let leaf tree name =
    let value = Value_tree.get_exn tree name |> Value_tree.to_value_exn in
    write [%string "%{prefix}.%{name}"] value
  in
  leaf tree "embedding";
  leaf tree "final_gain";
  let blocks = Value_tree.get_exn tree "blocks" in
  for i = 0 to config.layers - 1 do
    let i = Int.to_string i in
    let block = Value_tree.get_exn blocks i in
    List.iter
      [ "query"
      ; "key"
      ; "value"
      ; "project"
      ; "scale"
      ; "attention_gain"
      ; "up"
      ; "down"
      ; "mlp_gain"
      ]
      ~f:(fun name ->
        let value = Value_tree.get_exn block name |> Value_tree.to_value_exn in
        write [%string "%{prefix}.%{i}.%{name}"] value)
  done
;;

let () =
  let model = Clover_model.create ~config ~seed:654356 in
  let tokens xs =
    Tensor.indices xs |> Tensor.reshape ~dims:[: 2; config.context :] |> Value.of_tensor
  in
  let inputs = tokens [: 0; 2; 1; 0; 4; 13; 6; 3; 8; 3 :] in
  let targets = tokens [: 2; 1; 0; 4; 5; 6; 3; 8; 3; 15 :] in
  let key = Value.of_i64 #0L in
  let execution = Clover_model.Execution.float32 in
  let forward = Clover_model.forward ~config ~execution in
  let%fox loss (model : Clover_model.t) : (Value.t[@shape []]) =
    (forward [@fox]) ~key model inputs
    |> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets
  in
  let logits = Fox.jit ~result:`Host forward ~key model inputs in
  let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value loss) model in
  write_model "param" model;
  write_model "grad" gradient;
  write "logits" logits;
  write "loss" value
;;
