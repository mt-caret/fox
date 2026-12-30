open! Core
open! Ox

(** Require an explicit [-distributed] flag when running under [openxla-run]. *)
val distributed : bool Command.Param.t

(** Check the same fixed list of settings on every worker before any model collective.
    Single-process jobs skip the check. *)
val check_worker_settings : client:Openxla.Client.t -> (string * int64) iarray -> unit
