open! Core

module Unary : sig
  type t =
    | Neg
    | Sin
    | Cos
    | Sqrt
    | Exp
    | Log
    | Sigmoid
    | Tanh
    | Erf
    | Round_e4m3fn
    | Round_e5m2
  [@@deriving sexp, enumerate, compare, hash]
end

module Binary : sig
  type t =
    | Add
    | Sub
    | Mul
    | Div
    | Maximum
    | Minimum
    | Eq
    | Gt
    | Lt
  [@@deriving sexp, enumerate, compare, hash]
end

module Collective : sig
  type t =
    | Sum
    | Mean
    | All_gather of { replay_in_remat : bool }
    | Sum_scatter
    | Permute of int option iarray
    | All_to_all of
        { split_axis : int
        ; concat_axis : int
        }
  [@@deriving sexp_of, compare, hash]

  val transpose : t -> t
end

(** On a nonempty axis, the gather and scatter primitives clamp negative indices to zero
    and indices at or above the axis size to its last position. Public indexing operations
    check bounds before applying these primitives. [Update_slice] clamps the starting
    offset to the nearest position where the whole update fits. *)
type 'value t =
  | Unary of Unary.t * 'value
  | Binary of Binary.t * 'value * 'value
  | Cast of 'value * Type.Packed.t
  | Axis_index
  | Group_index of Mesh.Axis.t
  | Grouped of
      { operation : Collective.t
      ; axis : Mesh.Axis.t
      ; value : 'value
      }
  | Psum of 'value
  | Pmean of 'value
  | All_gather of
      { value : 'value
      ; replicas : int
      }
  | Psum_scatter of
      { value : 'value
      ; replicas : int
      }
  | Fp8_pullback of
      { value : 'value
      ; format : Operators_intf.Fp8.format
      ; scale : float
      }
  | Soft_cap of
      { input : 'value
      ; limit : float
      ; part : [ `Value | `Slope ]
      }
  | Online_log_softmax of 'value
  | Ragged_dot of
      { lhs : 'value
      ; rhs : 'value
      ; ids : 'value
      ; groups : int
      ; mode : [ `Matmul | `Matmul_transposed | `Outer_sum ]
      }
  | Custom of
      { primitive : Primitive.t
      ; operands : 'value iarray
      }
  | Quartet_linear of
      { input : 'value
      ; weight : 'value
      ; key : 'value
      ; pass : 'value Operators_intf.Quartet.pass
      }
  | Fused_qkv of
      { qkv : 'value
      ; cos : 'value
      ; sin : 'value
      ; eps : float
      ; query_scale : float
      ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
      }
  | Fused_attention of
      { qkv : 'value
      ; seed : 'value
      ; rate : float
      ; window : int option
      ; pass : [ `Forward | `Tangent of 'value | `Backward of 'value ]
      }
  | Fused_grouped_attention of 'value Operators_intf.Grouped_attention.t
  | Fused_layer_norm of
      { input : 'value
      ; weight : 'value
      ; eps : float
      ; kind : Operators_intf.Layer_norm.kind
      ; pass : 'value Operators_intf.Layer_norm.pass
      }
  | Random_bits of
      { key : 'value
      ; dims : int iarray
      }
  | Argsort of
      { value : 'value
      ; dim : int
      ; descending : bool
      }
  | Argmax of
      { value : 'value
      ; dim : int
      ; keep_dims : bool
      }
  | Take_along_axis of
      { value : 'value
      ; dim : int
      ; indices : 'value
      }
  | Scatter_add_along_axis of
      { value : 'value
      ; dim : int
      ; indices : 'value
      ; size : int
      }
  | Select of
      { mask : 'value
      ; on_true : 'value
      ; on_false : 'value
      }
  | Matmul of
      { lhs : 'value
      ; rhs : 'value
      ; precision : Matmul_precision.t
      ; out_type : Type.Packed.t option [@sexp.option]
      }
  | Transpose of 'value
  | Permute of
      { value : 'value
      ; axes : int iarray
      }
  | Sum of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Max of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Min of
      { value : 'value
      ; dims : [ `Just of int Nonempty_list.t | `All ]
      ; keep_dims : bool
      }
  | Broadcast of
      { value : 'value
      ; dims : int iarray
      }
  | Reshape of
      { value : 'value
      ; dims : int iarray
      }
  | Slice of
      { value : 'value
      ; dim : int
      ; start : int
      ; stop : int
      }
  | Update_slice of
      { base : 'value
      ; dim : int
      ; start : 'value
      ; update : 'value
      }
  | Concat of
      { values : 'value Nonempty_list.t
      ; dim : int
      }
  | Gather of
      { value : 'value
      ; dim : int
      ; indices : 'value
      }
  | Index_add of
      { base : 'value
      ; dim : int
      ; indices : 'value
      ; updates : 'value
      }
  | Scatter_add of
      { value : 'value
      ; dim : int
      ; indices : 'value
      ; size : int
      }
[@@deriving sexp_of, compare, hash]

val map : 'a t -> f:('a -> 'b) -> 'b t
val to_list : 'a t -> 'a list

(** Inspect a custom operation without relying on names. Use [Primitive.matches] to
    recover a particular declaration's static parameters. *)
val as_custom : 'a t -> (primitive:Primitive.t * operands:'a iarray) option

(** Whether evaluating the operation requires communication between replicas. *)
val is_collective : _ t -> bool

val is_replayed_gather : _ t -> bool

(** Replaying a collective adds a rendezvous. Only an explicitly requested gather may run
    again. [`Share_forward] also keeps replay barriers off the inputs to a backward call
    that reconstructs the forward operation and shares its results. *)
val checkpoint
  :  _ t
  -> policy:[ `Recompute | `Save_products ]
  -> [ `Recompute | `Save | `Share_forward ]

val eval : (module Operators_intf.S with type t = 'a) -> 'a t -> 'a
val to_string : 'a t -> f:('a -> string) -> string
val transpose_axes : rank:int -> int iarray
val inverse_permutation_exn : int iarray -> int iarray

(** Check an axis against the rank of [dims] and resolve a negative axis. *)
val normalize_dim : int iarray -> int -> int Or_error.t

(** The index tensor and its exclusive upper bound for gather and scatter. Raises if the
    gather axis is invalid. Other operations return [None]. *)
val index_bound : 'a t -> dims:('a -> int iarray) -> ('a * int) option

(** Replace [length] consecutive dimensions starting at the nonnegative [dim] with
    [with_]. A length of zero inserts dimensions, including at the end. *)
val replace_dims : int iarray -> dim:int -> length:int -> with_:int iarray -> int iarray

val infer_shape : Shape.t t -> Shape.t Or_error.t
val infer_shape_exn : Shape.t t -> Shape.t

module Make_operators (M : sig
    type 'a op := 'a t
    type t [@@deriving sexp_of]

    val of_float : type_:Type.Precision.t -> float -> t
    val axis_size : unit -> int
    val indices : int iarray -> t
    val eval : t op -> t
    val shape : t -> Shape.t
  end) : Operators_intf.S with type t := M.t
