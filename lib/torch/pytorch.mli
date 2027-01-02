(** A PyTorch (libtorch) backend for fox: an interpreter that evaluates fox tensor
    programs on [Torch.Tensor.t]s, primarily so results can be differential-tested against
    the eager [Tensor] backend.

    Fox [Float], [Float32] and [Bfloat16] map to Torch [Double], [Float] and [BFloat16]
    respectively. Integers map to [Int64]. Booleans are stored as 0/1 bytes and map to
    Torch [Uint8]. Torch comparisons produce [Bool] tensors, which convert back to Fox
    booleans. *)

open! Core
open! Fox_core

(** Optional implementation for [Fox.Primitive.declare]. Return a tensor on [device],
    including for an operation with no operands. Do not mutate or retain inputs. *)
module Primitive : sig
  val backend
    : (device:Torch.Device.t -> Torch.Tensor.t iarray -> Torch.Tensor.t) Type_equal.Id.t
end

(** The tensor primitives implemented over [Torch.Tensor.t]. Mirrors the eager [Tensor]
    backend op-for-op via [Op.Make_operators]. *)
module Backend : Operators_intf.S with type t = Torch.Tensor.t

module For_testing : sig
  (** Evaluate a raw operation with valid shapes and normalized axes. Out-of-bounds
      indices are clamped to the nearest endpoint. *)
  val eval_unchecked : Torch.Tensor.t Op.t -> Torch.Tensor.t
end

(** Converts a fox eager tensor to a torch tensor via bigarrays. *)
val of_tensor : Tensor.t -> Torch.Tensor.t

(** Converts a torch tensor back to a fox eager tensor via bigarrays. *)
val to_tensor : Torch.Tensor.t -> Tensor.t

(** [handle ~f] runs [f], interpreting each fox [Op] it performs through libtorch.
    Analogous to [Handler.eval], but evaluating on torch tensors. *)
val handle : f:(unit -> 'a) -> 'a

(** Copy a host value to [device]. Reuse storage for an existing Torch value on that
    device. Passing a value from another backend or device raises. *)
val device_put : device:Torch.Device.t -> Value.t -> Value.t

(** Return the Torch device, or [None] for a host value. Other backends raise. *)
val device : Value.t -> Torch.Device.t option

(** Evaluate Fox operations through libtorch on [device], keeping intermediate tensors and
    their outputs there. Returning a literal or untouched host argument leaves it on the
    host. Pass weights through [device_put] before a loop to avoid repeated uploads.
    [Value.to_tensor_exn] copies a result back. Index validation can still read indices on
    the host. *)
val handle_on_device : device:Torch.Device.t -> f:(unit -> 'a) -> 'a
