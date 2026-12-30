open! Core
open! Ox
open! Expect_test_helpers_core
open Openxla

(* Alias validation runs during staging, before CUDA or Triton compilation. *)
let call ?second (aliases @ local) =
  Backend.load "../native/libopenxla.so";
  let shape = Shape.create_iarray F32 [: 4 :] in
  let builder = Builder.create "kernel_aliases" in
  let input index = Op.parameter builder ~index shape in
  Op.unsafe_triton_call
    ~name:"kernel"
    ~ir:"module {}"
    ~grid:(~x:1, ~y:1, ~z:1)
    ~num_warps:1
    ~num_stages:1
    ~aliases
    ~results:[: shape; Option.value second ~default:shape :]
    [: input 0; input 1 :] [@nontail]
;;

let%expect_test "Triton aliases require distinct indices and matching shapes" =
  let alias ~parameter ~output = { Op.parameter; output } in
  let first = alias ~parameter:0 ~output:0 in
  require_does_raise (fun () -> call [: first; first; first :]);
  [%expect {| (Invalid_argument "Openxla: more aliases than outputs") |}];
  require_does_raise (fun () -> call [: alias ~parameter:Int.max_value ~output:0 :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Alias parameter or output index out of range\")") |}];
  require_does_raise (fun () -> call [: alias ~parameter:0 ~output:(-1) :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Alias parameter or output index out of range\")") |}];
  require_does_raise (fun () -> call [: first; alias ~parameter:0 ~output:1 :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: A parameter or output cannot have multiple aliases\")") |}];
  require_does_raise (fun () -> call [: first; alias ~parameter:1 ~output:0 :]);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: A parameter or output cannot have multiple aliases\")") |}];
  let pair = [: first; alias ~parameter:1 ~output:1 :] in
  require_does_raise (fun () -> call ~second:(Shape.create_iarray S32 [: 4 :]) pair);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Alias parameter and output must have the same type and dimensions\")") |}];
  require_does_raise (fun () -> call ~second:(Shape.create_iarray F32 [: 2; 2 :]) pair);
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Alias parameter and output must have the same type and dimensions\")") |}]
;;

let%expect_test "crossed aliases apply to the kernel alone" =
  let aliases =
    [: { Op.parameter = 1; output = 0 }; { Computation.parameter = 0; output = 1 } :]
  in
  call aliases |> Computation.tuple_iarray |> Computation.to_hlo_text |> print_endline;
  [%expect
    {|
    HloModule kernel_aliases.1, entry_computation_layout={(f32[4]{0}, f32[4]{0})->(f32[4]{0}, f32[4]{0})}

    ENTRY kernel_aliases.1 {
      name.3 = f32[4]{0} parameter(0)
      name.2 = f32[4]{0} parameter(1)
      custom-call.1 = (f32[4]{0}, f32[4]{0}) custom-call(name.3, name.2), custom_call_target="__gpu$xla.gpu.triton", operand_layout_constraints={f32[4]{0}, f32[4]{0}}, output_to_operand_aliasing={{0}: (1, {}), {1}: (0, {})}, frontend_attributes={xla.no_invariant_operands="1,0"}, backend_config={debug = false, global_scratch_memory_size = 0 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32, ir = "module {}", is_tma_allowed = false, name = "kernel", num_stages = 1 : i32, num_warps = 1 : i32}
      get-tuple-element.2 = f32[4]{0} get-tuple-element(custom-call.1), index=0
      get-tuple-element.3 = f32[4]{0} get-tuple-element(custom-call.1), index=1
      ROOT tuple.1 = (f32[4]{0}, f32[4]{0}) tuple(get-tuple-element.2, get-tuple-element.3)
    }
    |}]
;;
