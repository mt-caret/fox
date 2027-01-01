open! Core
open! Expect_test_helpers_core
open! Fox_core

let scalar x = Value.of_float x
let vector xs = Value.of_tensor (Tensor.of_list Float xs)
let pair = Fox.Spec.pair Fox.Spec.value Fox.Spec.value
let reversed = Fox.Spec.map pair ~f:Tuple2.swap ~f_inverse:Tuple2.swap

let input pair =
  Fox.Spec.map
    pair
    ~f:(fun (carry, input) -> ~carry, ~input)
    ~f_inverse:(fun (~carry, ~input) -> carry, input)
;;

let output pair =
  Fox.Spec.map
    pair
    ~f:(fun (carry, output) -> ~carry, ~output)
    ~f_inverse:(fun (~carry, ~output) -> carry, output)
;;

let%expect_test "a hand-written scan spec must put the carry first even if outputs alias \
                 it"
  =
  let check ~input:arg ~output:result ~init ~f =
    let step =
      Fox.Fn.create ~name:"advance" ~input:(input arg) ~output:(output result) f
    in
    require_does_raise (fun () ->
      eval ~f:(fun () -> Fox.Control.scan step ~init (vector [ 2.; 3. ])))
  in
  check ~input:pair ~output:reversed ~init:(scalar 1.) ~f:(fun (~carry, ~input) ->
    ~carry:(Value.add carry input), ~output:carry);
  [%expect
    {|
    (Invalid_argument
     "Fox.Control.scan: both step specs must put the carry first")
    |}];
  check
    ~input:reversed
    ~output:pair
    ~init:(vector [ 1.; 2. ])
    ~f:(fun (~carry, ~input) -> ~carry:(Value.add carry carry), ~output:input);
  [%expect
    {|
    (Invalid_argument
     "Fox.Control.scan: both step specs must put the carry first")
    |}];
  let module Extra = struct
    include Value.Tuple2

    let tree_of_t (a, b) =
      Fox.Spec.node
        [ "fst", Value.tree_of_t a; "snd", Value.tree_of_t b; "extra", Value.tree_of_t a ]
    ;;
  end
  in
  check
    ~input:(Fox.Spec.tree (module Extra))
    ~output:pair
    ~init:(scalar 1.)
    ~f:(fun (~carry, ~input) -> ~carry:(Value.add carry input), ~output:carry);
  [%expect
    {|
    (Invalid_argument
     "Fox.Control.scan: expected exactly two fields, fst and snd")
    |}];
  let module Renamed = struct
    include Value.Tuple2

    let tree_of_t (a, b) =
      Fox.Spec.node [ "left", Value.tree_of_t a; "right", Value.tree_of_t b ]
    ;;
  end
  in
  check
    ~input:(Fox.Spec.tree (module Renamed))
    ~output:pair
    ~init:(scalar 1.)
    ~f:(fun (~carry, ~input) -> ~carry:(Value.add carry input), ~output:carry);
  [%expect
    {|
    (Invalid_argument
     "Fox.Control.scan: expected exactly two fields, fst and snd")
    |}]
;;

let%expect_test "a branch with a different spec keeps its labelled outputs" =
  let body x = ~carry:x, ~output:(Value.neg x) in
  let branch spec =
    Fox.Fn.create ~name:"branch" ~input:Fox.Spec.scalar ~output:(output spec) body
  in
  let%fox call ~(predicate : (Value.t[@shape []])) (x : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape []])
    =
    Fox.Control.cond ~predicate ~on_true:(branch pair) ~on_false:(branch reversed) x
  in
  let check predicate =
    let predicate = Value.of_tensor (Tensor.of_lit Bool predicate) in
    let ~carry, ~output = Fox.jit ~result:`Host call ~predicate (scalar 3.) in
    print_s [%message (carry : Value.t) (output : Value.t)]
  in
  check true;
  [%expect {|
    ((carry  (Tensor 3  Float))
     (output (Tensor -3 Float)))
    |}];
  check false;
  [%expect {|
    ((carry  (Tensor 3  Float))
     (output (Tensor -3 Float)))
    |}]
;;
