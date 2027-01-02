open! Core
open! Expect_test_helpers_core
open Openxla

let%expect_test "plugin and metal client argument validation" =
  require_does_raise (fun () -> Client.plugin ~name:"" ~path:"/tmp/plugin.dylib" ());
  [%expect {| (Invalid_argument "Openxla: empty PJRT plugin name") |}];
  require_does_raise (fun () -> Client.plugin ~name:"mtl" ~path:"" ());
  [%expect {| (Invalid_argument "Openxla: empty PJRT plugin path") |}];
  require_does_raise (fun () -> Client.metal ~plugin:"" ());
  [%expect {| (Invalid_argument "Openxla: empty Metal plugin path") |}];
  require_does_raise (fun () -> Client.metal ~plugin:"/tmp/plugin.dylib" ~name:"" ());
  [%expect {| (Invalid_argument "Openxla: empty PJRT plugin name") |}];
  if Option.is_none (Sys.getenv "OPENXLA_METAL_PLUGIN")
  then (
    require_does_raise (fun () -> Client.metal ());
    [%expect
      {|
      (Invalid_argument
       "Openxla: pass ~plugin or set OPENXLA_METAL_PLUGIN to a Metal PJRT plugin")
      |}])
;;
