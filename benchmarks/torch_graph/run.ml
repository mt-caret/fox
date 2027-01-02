open! Core
open! Ox

let main ~so_path =
  let cubin_dir = Filename.dirname so_path in
  let device = Torch.Device.Cuda 0 in
  let module T = Torch.Tensor in
  let evaluate =
    let runner = Torch.Aoti_runner.load ~device ~so_path ~cubin_dir () in
    fun x ->
      let input = T.of_float2 ~device [| [| x; 2. |]; [| 3.; 4. |] |] in
      Torch.Aoti_runner.run runner [ input ]
  in
  let results = List.map [ 1.; 2. ] ~f:evaluate in
  List.map results ~f:(function
    | [ y; dx ] -> ~loss:(T.to_float0_exn y), ~gradient:(T.to_float2_exn dx)
    | outputs -> failwithf "Unexpected output count %d" (List.length outputs) ())
;;

let () =
  let result = main ~so_path:(Sys.get_argv ()).(1) in
  print_s [%sexp (result : (loss:float * gradient:float array array) list)]
;;
