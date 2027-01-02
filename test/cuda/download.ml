open! Core
open! Ox
open! Fox_core

let run client =
  let transfers = Fox_jit.Transfers.create () in
  let negate =
    Staged.unstage
      (Fox_jit.jit'
         ~client
         ~dispatch:`Async
         ~transfers
         ~donate:List.return
         ~f:Value.neg
         ())
  in
  let input =
    Tensor.of_list Float32 [ 1.5s; -2.0s ]
    |> Value.of_tensor
    |> Fox_jit.device_put ~client ~transfers
  in
  let storage = Tensor.of_list Float32 [ 9.0s; 0.0s; 0.0s; 9.0s ] in
  let dst = Tensor.sub_left storage ~pos:1 ~len:2 in
  let step input ~expected =
    let result = negate input in
    Fox_jit.blit_to_tensor result ~dst;
    let actual = List.init 4 ~f:(fun i -> Tensor.get_exn Float32 storage [: i :]) in
    [%test_eq: Float32.t list] actual expected;
    result
  in
  let next = step input ~expected:[ 9.0s; -1.5s; 2.0s; 9.0s ] in
  let final = step next ~expected:[ 9.0s; 1.5s; -2.0s; 9.0s ] in
  Fox_jit.release final;
  [%test_eq: int] (Fox_jit.Transfers.downloads transfers) 2;
  [%test_eq: int] (Fox_jit.Transfers.downloaded_elements transfers) 4;
  [%test_eq: int] (Fox_jit.Transfers.donations transfers) 2;
  print_s
    [%message "CUDA downloads into a reusable slice" (transfers : Fox_jit.Transfers.t)]
;;
