@@ portable

(** Private C primitives. [Openxla] manages ownership of the returned handles. *)

open! Base
open! Ox_kernel

type client : value mod contended portable

type distributed =
  { coordinator_address : string
  ; process_id : int
  ; num_processes : int
  ; timeout_seconds : int
  }

type buffer_handle : value mod contended portable
type buffer = { handle : buffer_handle @@ aliased } [@@unboxed]

type argument =
  | Borrow of buffer @@ aliased
  | Donate of buffer

type alias =
  { parameter : int
  ; output : int
  }

type collective =
  | All_reduce_sum
  | All_gather
  | Reduce_scatter_sum
  | Replica_rank
  | All_to_all

type builder
type op
type computation : value mod contended portable
type executable : value mod contended portable
type shape = int * int iarray
type ('a, 'b) host = ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t

val load : string -> unit
val client : int -> client

val gpu
  :  string
  -> int iarray @ local
  -> float
  -> bool
  -> distributed:distributed option
  -> client

val plugin : name:string -> path:string -> client
val shutdown : client -> unit
val client_info : client -> string * string
val cuda_capability : client -> string
val device_count : client -> local_only:bool -> int
val process_index : client -> int
val element_type : ('a, 'b) Bigarray.kind -> int
val bytes_in_use : client -> int64
val buffer : client -> device:int -> ('a, 'b) host @ local -> bool -> buffer_handle
val buffer_device : buffer @ local -> int
val buffer_retain : buffer @ local -> buffer_handle
val buffer_release : buffer @ local -> unit
val buffer_reference_count : buffer @ local -> int
val buffer_donated_parameter : buffer @ local -> int
val buffer_shape : buffer @ local -> shape
val buffer_await_ready : buffer @ local -> unit
val buffer_copy : buffer @ local -> ('a, 'b) host @ local -> bool -> unit
val builder : string -> builder
val parameter : builder -> int -> int iarray @ local -> int -> string -> op
val constant : builder -> ('a, 'b) host @ local -> bool -> op
val scalar_f32 : builder -> f32 -> op
val scalar_f64 : builder -> f64 -> op
val scalar_s32 : builder -> i32 -> op
val scalar_s64 : builder -> i64 -> op
val scalar_pred : builder -> bool -> op
val binary : int -> op -> op -> op
val dot : precision:int -> batched:bool -> f32_output:bool -> op -> op -> op
val ragged_dot : mode:int -> sizes:op -> lhs:op -> rhs:op -> op
val nvfp4_dot : lhs:op -> rhs:op -> lhs_scales:op -> rhs_scales:op -> scale:op -> op

val packed_nvfp4_dot
  :  lhs:op
  -> rhs:op
  -> lhs_scales:op
  -> rhs_scales:op
  -> scale:op
  -> op

val cudnn_attention
  :  window:int
  -> backward:bool
  -> rate:float
  -> op iarray @ local
  -> op iarray

val separate_attention : window:int -> slots_per_row:int -> op iarray @ local -> op iarray
val unary : int -> op -> op

val triton_call
  :  string
  -> op iarray @ local
  -> shape iarray @ local
  -> alias iarray @ local
  -> op iarray

val optimization_barrier_many : op iarray @ local -> op iarray
val select : op -> op -> op -> op
val slice : op -> int iarray @ local -> int iarray @ local -> int iarray @ local -> op
val dynamic_update_slice : op -> op -> op iarray @ local -> op
val replica_id : builder -> op

val collective
  :  collective
  -> op
  -> axis:int
  -> concat_axis:int
  -> replicas:int
  -> members:int iarray iarray
  -> op

val collective_permute : op -> targets:int option iarray @ local -> op
val iota : builder -> int -> int iarray @ local -> int -> op
val argsort : op -> int -> bool -> op
val gather : op -> int -> op -> op
val index_add : op -> int -> op -> op -> op
val concatenate : op iarray @ local -> int -> op
val reshape : op -> int iarray @ local -> op
val transpose : op -> int iarray @ local -> op
val reduce : int -> op -> int iarray @ local -> op
val broadcast : op -> int iarray @ local -> int iarray @ local -> op
val convert : op -> int -> op
val bitcast : op -> int -> op
val op_shape : op @ local -> shape
val computation : op iarray @ local -> bool -> alias iarray @ local -> computation

val while_loop
  :  computation @ local
  -> computation @ local
  -> op iarray @ local
  -> op iarray

val conditional
  :  op
  -> computation @ local
  -> op iarray @ local
  -> computation @ local
  -> op iarray @ local
  -> op iarray

val hlo_text : computation -> string
val compile : replicated:bool -> client -> computation -> executable

val execute
  :  ?asynchronous:bool
  -> executable
  -> buffer iarray @ local
  -> argument list @ local
  -> buffer array

val execute_replicated
  :  asynchronous:bool
  -> executable
  -> buffer iarray iarray @ local
  -> argument list list @ local
  -> buffer array array
