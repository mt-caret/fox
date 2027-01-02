open! Core
open! Ox

let main ~so_path =
  let cubin_dir = Filename.dirname so_path in
  let module R = Torch_refcounted in
  let device = R.Device.Cuda 0 in
  let runner = R.Aoti_runner.load ~device ~so_path ~cubin_dir () in
  List.map [ 1.; 2. ] ~f:(fun x ->
    R.Tensor.with_rc_scope (fun () ->
      let input = R.Tensor.of_float2 ~device [| [| x; 2. |]; [| 3.; 4. |] |] in
      match R.Aoti_runner.run runner [ input ] with
      | [ y; dx ] ->
        ~loss:(R.Tensor.to_float0_exn y), ~gradient:(R.Tensor.to_float2_exn dx)
      | _ -> failwith "Expected a loss and a gradient"))
;;

let () =
  let result = main ~so_path:(Sys.get_argv ()).(1) in
  print_s [%sexp (result : (loss:float * gradient:float array array) list)]
;;
