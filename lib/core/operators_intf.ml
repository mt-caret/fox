open! Core

module type S = sig
  type t

  val neg : t -> t
  val sin : t -> t
  val cos : t -> t
  val sqrt : t -> t
  val exp : t -> t
  val log : t -> t
  val sigmoid : t -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val eq : t -> t -> t
  val gt : t -> t -> t
  val lt : t -> t -> t

  (** Multiplies matrices on their last two axes. Leading axes broadcast from the right. A
      vector on the left acts as a row, and one on the right as a column. The temporary
      axes are removed from the result, so two vectors give a scalar. *)
  val matmul : t -> t -> t

  (** Swaps the final two axes, preserving any leading batch axes. Requires rank >= 2. *)
  val transpose : t -> t

  (** [permute t ~axes] takes output axis [i] from input axis [axes.:(i)]. [axes] must
      list each zero-based input axis exactly once. *)
  val permute : t -> axes:int iarray -> t

  val reshape : t -> dims:int iarray -> t

  (** [slice x ~dim ~start ~stop] takes the half-open interval from [start] to [stop] on
      one axis, preserving rank. Requires [0 <= start <= stop <= size]. For all indexing
      operations, negative [dim] counts from the end. *)
  val slice : t -> dim:int -> start:int -> stop:int -> t

  (** Concatenate along [dim]. All types, ranks and other dimensions must match. *)
  val concat : t Nonempty_list.t -> dim:int -> t

  (** [gather x ~dim ~indices] selects slices in the given order, replacing the length of
      [dim] with the number of indices. Indices are static, zero-based and in bounds.
      Repeated indices are allowed. *)
  val gather : t -> dim:int -> indices:int iarray -> t

  (** The transpose of [gather]. Add slices of a float tensor to a zero tensor with length
      [size] on [dim], summing contributions at repeated indices. *)
  val scatter_add : t -> dim:int -> indices:int iarray -> size:int -> t

  val sum : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t
  val mean : ?dims:[ `Just of int Nonempty_list.t | `All ] -> ?keep_dims:bool -> t -> t

  val var
    :  ?dims:[ `Just of int Nonempty_list.t | `All ]
    -> ?keep_dims:bool
    -> ?correction:bool
    -> t
    -> t

  val std
    :  ?dims:[ `Just of int Nonempty_list.t | `All ]
    -> ?keep_dims:bool
    -> ?correction:bool
    -> t
    -> t

  val softmax : dim:int -> t -> t
  val broadcast : t -> dims:int iarray -> t
  val scale : t -> float -> t

  module O : sig
    val ( ~- ) : t -> t
    val ( + ) : t -> t -> t
    val ( - ) : t -> t -> t
    val ( * ) : t -> t -> t
    val ( / ) : t -> t -> t
    val ( = ) : t -> t -> t
    val ( > ) : t -> t -> t
    val ( < ) : t -> t -> t
  end
end
