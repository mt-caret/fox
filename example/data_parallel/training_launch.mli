open! Core
open! Ox

(** Require an explicit [-distributed] flag when running under [openxla-run]. *)
val distributed : bool Command.Param.t
