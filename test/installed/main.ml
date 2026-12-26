open! Core
open! Fox_core

let () =
  let f x = grad' ~x ~f:(fun x -> Value.O.(x * x)) in
  let run = Staged.unstage (Fox_jit.jit' ~result:`Host ~f ()) in
  let x = Value.of_float 3. in
  [%test_eq: float] (Value.to_float_exn (eval ~f:(fun () -> f x))) 6.;
  [%test_eq: float] (Value.to_float_exn (run x)) 6.
;;
