open! Core

type t =
  | Active
  | Total
  | Wide

let flag =
  let open Command.Param in
  let budget =
    Command.Arg_type.create (function
      | "active" -> Active
      | "total" -> Total
      | "wide" -> Wide
      | _ -> invalid_arg "Expected active, total or wide")
  in
  flag
    "-dense"
    (optional budget)
    ~doc:"active|total|wide Match the MoE parameter count with dense layers"
;;

let configure (config : Model.Config.t) = function
  | None -> config
  | Some Active -> { config with dense_baseline = Some `Active }
  | Some Total -> { config with dense_baseline = Some `Total }
  | Some Wide -> Model.Config.wider config
;;

let name = function
  | None -> "moe"
  | Some Active -> "active"
  | Some Total -> "total"
  | Some Wide -> "wide"
;;
