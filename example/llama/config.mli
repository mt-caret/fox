open! Core

(** A narrow subset of Hugging Face Llama configurations with grouped attention, standard
    split-half RoPE and untied output weights. *)
type t = private
  { width : int
  ; layers : int
  ; heads : int
  ; kv_heads : int
  ; depth : int
  ; intermediate : int
  ; vocabulary : int
  ; context : int
  ; eps : float
  ; theta : float
  }

val load_exn : string -> t
val parse : Yojson.Basic.t -> t
