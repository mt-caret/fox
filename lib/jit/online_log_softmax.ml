open! Core
open! Ox_kernel
module X = Openxla.Op
module Shape = Openxla.Shape

let lower ?report input =
  (* Both consumers must see the same rounded logits. Otherwise XLA can remove a Float32
     -> Bfloat16 -> Float32 cast on the subtraction path while the row statistics kernel
     still receives Bfloat16. A one-class loss can go negative. *)
  let input = X.optimization_barrier input in
  let shape = X.shape input in
  let dims = Shape.dims_iarray shape in
  let width = Iarray.last_exn dims in
  let rows = Shape.num_elements shape / width in
  let stat = Shape.create_iarray F32 (Iarray.subo dims ~len:(Iarray.length dims - 1)) in
  let ir =
    String.substr_replace_all
      Online_log_softmax_source.template
      ~pattern:"$WIDTH"
      ~with_:(Int.to_string width)
  in
  let kernel = "online_log_softmax" in
  match
    X.unsafe_triton_call
      ~name:kernel
      ~ir
      ~grid:(~x:rows, ~y:1, ~z:1)
      ~num_warps:4
      ~num_stages:1
      ~results:[: stat; stat :]
      [: input :]
  with
  | [: peak; log_total :] ->
    Option.iter report ~f:(fun f ->
      f ~kernel [%message "selected" (rows : int) (width : int)]);
    (* Leave this elementwise work in XLA. Its sparse gather and pullback can fuse these
       subtractions without writing the dense Float32 log probabilities. *)
    let axes = Iarray.init (Iarray.length dims - 1) ~f:Fn.id in
    let expand t = X.broadcast_in_dim_iarray t ~dims ~axes in
    X.sub (X.sub (X.convert input F32) (expand peak)) (expand log_total)
  | _ -> assert false
;;
