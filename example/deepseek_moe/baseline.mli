open! Core

type t =
  | Active
  | Total
  | Wide

val flag : t option Command.Param.t
val configure : Model.Config.t -> t option -> Model.Config.t
val name : t option -> string
