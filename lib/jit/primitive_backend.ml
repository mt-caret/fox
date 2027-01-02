open! Core
open! Fox_core

type target =
  [ `Cpu
  | `Cuda of Openxla.Client.Cuda_capability.t option Lazy.t
  | `Plugin of string
  ]

type context =
  { builder : Openxla.Builder.t
  ; operands : Openxla.Op.t iarray
  ; shape : Shape.t
  ; target : target
  ; unique_producer : int -> Fox_core.Primitive.t option
  ; random_bits : key:Openxla.Op.t -> dims:int iarray -> Openxla.Op.t
  ; check_capacity : overflow:Openxla.Op.t -> unit
  ; report : (kernel:string -> Sexp.t -> unit) option
  }

let backend : (context -> Openxla.Op.t) Type_equal.Id.t =
  Type_equal.Id.create ~name:"jit" sexp_of_opaque
;;
