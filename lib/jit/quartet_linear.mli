open! Core
open! Fox_core
module X = Openxla.Op

type kernels

(** Select the pair of conversion kernels supported by every device on a CUDA client. *)
val select : Openxla.Client.Cuda_capability.t option -> kernels

(** Lower the four-over-six NVFP4 forward pass and the two randomized Quartet II gradient
    products. The CPU path decodes the same rounded values before the dot. *)
val lower
  :  Openxla.Builder.t
  -> kernels:kernels option
  -> random_bits:(key:X.t -> dims:int iarray -> X.t)
  -> key:X.t
  -> weight:X.t
  -> pass:X.t Operators_intf.Quartet.pass
  -> X.t
  -> X.t
