open! Core
open! Fox_core
module Dim = Dim
module Mesh = Mesh
module Sharding = Sharding
module Parallel = Value.Parallel
module Primitive = Primitive
module Shape = Shape
module Spec = Spec
module Tensor = Tensor
module Type = Type
module Value = Value

(** Run [f] eagerly on host tensors, including any [Primitive.eager] implementations.
    Operations on device-backed values first copy their operands to the host. *)
val eval : f:(unit -> 'a) -> 'a

module Fn : sig
  (** The curried views of a function and its two directional derivatives. [let%fox]
      generates all three from the same argument list. *)
  type ('a, 'b, 'call, 'jvp, 'vjp) calls =
    { curry : ('a -> 'b) -> 'call
    ; jvp : ('a -> tangents:'a -> value:'b * tangent:'b) -> 'jvp
    ; vjp : ('a -> cotangents:'b -> value:'b * cotangent:'a) -> 'vjp
    }

  (** ['f] is the tupled function type. The other parameters describe the calls for the
      original result, the gradient and the value/gradient pair respectively. *)
  type ('f, 'calls, 'grad, 'both) descriptor

  type ('a, 'b, 'call) packed =
    ( 'a
      , 'b
      , 'call
      , 'a -> tangents:'a -> value:'b * tangent:'b
      , 'a -> cotangents:'b -> value:'b * cotangent:'a )
      calls

  (** A custom call with a single packed input for subsequent transforms. *)
  type ('f, 'call) with_call =
    ( 'f
      , ('a, 'b, 'call) packed
      , ('a, 'a, 'a -> 'a) packed
      , ('a, value:Value.t * gradient:'a, 'a -> value:Value.t * gradient:'a) packed )
      descriptor
    constraint 'f = 'a -> 'b

  type 'f t = ('f, 'f) with_call constraint 'f = 'a -> 'b

  type relation =
    [ `Equal
    | `Not_equal
    | `Less
    | `Less_equal
    | `Greater
    | `Greater_equal
    ]
  [@@deriving sexp_of]

  (** Requirements run in declaration order after binding input axes and before evaluating
      dimension arithmetic. For example, [heads > 0] guards both a later requirement
      [n mod heads = 0] and a shape containing [n / heads]. *)
  type requirement =
    { lhs : Dim.t
    ; relation : relation
    ; rhs : Dim.t
    }
  [@@deriving sexp_of]

  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : requirement list
    }
  [@@deriving sexp_of]

  val create
    :  ?requires:requirement list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> ('a -> 'b)
    -> ('a -> 'b) t

  (** Used by [let%fox] to pack curried arguments and check intermediate shapes in the
      current call's dimension environment. *)
  type check_shape = Value.t Spec.t -> Value.t -> Value.t

  val create_with_calls
    :  ?requires:requirement list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> calls:(('a, 'b, _, _, _) calls as 'calls)
    -> grad:(('a, 'a, _, _, _) calls as 'grad)
    -> grad_and_value:(('a, value:Value.t * gradient:'a, _, _, _) calls as 'both)
    -> (check_shape:check_shape -> 'a -> 'b)
    -> ('a -> 'b, 'calls, 'grad, 'both) descriptor

  val create_with_call
    :  ?requires:requirement list
    -> name:string
    -> input:'a Spec.t
    -> output:'b Spec.t
    -> curry:(('a -> 'b) -> 'call)
    -> (check_shape:check_shape -> 'a -> 'b)
    -> ('a -> 'b, 'call) with_call

  (** Keep the checked function and its specs, using a single tupled argument even when
      accessed through [@fox]. *)
  val tupled : ('a -> 'b, _, _, _) descriptor -> ('a -> 'b) t

  (** The checked OCaml function used by [(f [@fox])]. *)
  val curried : ('a -> 'b, ('a, 'b, 'call, _, _) calls, _, _) descriptor -> 'call

  val input : ('a -> 'b, _, _, _) descriptor -> 'a Spec.t
  val output : ('a -> 'b, _, _, _) descriptor -> 'b Spec.t
  val signature : ('f, _, _, _) descriptor -> signature

  (** Check the contract in a fresh dimension environment and run the body under the
      caller's effect handler. *)
  val call : ('a -> 'b, _, _, _) descriptor -> 'a -> 'b

  val trace
    :  ('a -> 'b, _, _, _) descriptor
    -> in_tree_def:Value_tree.Def.t
    -> Value.t Expr.t
end

(** Checkpoint the function body during reverse-mode differentiation. The default
    [`Recompute] retains collective results unless an individual gather opts into replay
    with [~replay_in_remat:true]. It replays other intermediates. [`Save_products] also
    saves dense and grouped matrix products, both forms of fused attention and custom
    primitives declared with [~cost:`Product]. See [Fox_core.remat] for recomputation and
    lifetime semantics. *)
val remat
  :  ?policy:[ `Recompute | `Save_products ]
  -> ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor
  -> ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor

(** [custom_jvp fn ~tangent] preserves [fn]'s labels and shape contract. The [tangent]
    descriptor receives [~input], [~primal] (the result of [fn]) and [~tangent] in that
    order. Return a tangent with the same tree, shapes and floating-point types as
    [~primal]. [vjp] and [grad] transpose this linear map.

    Use sums, products with coefficients independent of [~tangent], linear shape
    operations and selection on primal predicates. Fox conservatively rejects operations
    without a known linear transpose on a tangent-dependent path. Use a literal zero or
    its broadcast for a constant output's tangent. Structured control flow can compute
    tangent-independent coefficients. For selection between two tangents use
    [Value.select] on a primal predicate. Pass all traced tensors explicitly. A rule may
    take [Int64] and [Bool] operands such as indices and masks alongside differentiated
    floats. Read them from [~input]. Their slots in [~tangent] contain zeros of the
    original type. Differentiate an enclosing function with respect to its floating-point
    arguments. Close over static configuration when constructing the descriptors. *)
val custom_jvp
  :  ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor
  -> tangent:((input:'a * primal:'b * tangent:'a) -> 'b, _, _, _) Fn.descriptor
  -> ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor

(** [custom_vjp fn ~residuals ~forward ~backward] calls [fn] for ordinary evaluation.
    During reverse differentiation [forward] must produce the same floating-point result
    and the saved values described by [~residuals]. Use [Spec.unit] when saving nothing.
    [backward] takes [~residuals] and [~cotangents], in that order, and returns the input
    cotangents with the original tree, shapes and element types.

    Pass traced operands explicitly. When differentiating an enclosing function with
    respect to its floating-point inputs, [Int64] and [Bool] arguments to the rule are
    constants. Their slots in the result of [backward] are ignored. You can return the
    indices or masks themselves.

    Each live call runs [backward] once per pullback, with accumulated output cotangents
    and zeros for unused results. [remat] can recompute explicit residuals under the same
    rules as ordinary operations. Higher derivatives differentiate [forward] and
    [backward] using their own operations, including the dependence of residuals on the
    input. Direct [jvp] and [Fox_core.linearize] require a forward rule and raise on a
    VJP-only rule. *)
val custom_vjp
  :  ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor
  -> residuals:'r Spec.t
  -> forward:('a -> value:'b * residuals:'r, _, _, _) Fn.descriptor
  -> backward:((residuals:'r * cotangents:'b) -> 'a, _, _, _) Fn.descriptor
  -> ('a -> 'b, 'calls, 'grad, 'both) Fn.descriptor

(** Compile with the labels and currying of the declaration. By default each input tree,
    shape and element type is traced once. Contracts are checked during tracing.

    Traced values belong to the trace that created them. Passing them to another [jit] or
    capturing them in it raises [Invalid_argument]. Inside [jit], call a helper with
    [(helper [@fox])] to trace it as part of the surrounding function.

    The trace retains captured constants across calls with compatible inputs. Pass
    [~retrace:true] to read changing captures on every call. As in [Fox_jit.jit], results
    stay on the device unless [~result:`Host] is requested. [donate] receives the packed
    input and consumes the selected device values, including aliases. With
    [~check_indices:false], invalid indices clamp to the nearest endpoint without raising.
    This skips the device bounds check and its scalar download.

    Blocking dispatch lets Fox collect unreachable buffers and retry an execution once if
    it runs out of memory, provided the caller did not donate any inputs. This is the
    default.

    [~dispatch:`Async] can return device values before execution finishes. Pass them
    directly into later calls. Reading the results or calling [Fox_jit.block_until_ready]
    waits and reports deferred errors without retrying. Donation invalidates the inputs at
    submission. Host results and device bounds checks still wait before returning. *)
val jit
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> 'call

(** Like [jit], taking one input in the same form as [Fn.call]. Multiple arguments form a
    tuple in declaration order, preserving labels. *)
val jit_uncurried
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?retrace:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, _, _, _) Fn.descriptor
  -> 'a
  -> 'b

(** Run the same function on every device. Pass an immutable array of packed inputs, one
    per local device in client order. Each input has the shape declared by the function.
    The outer array is separate from the tensor axes. The result has one entry per local
    device in the same order.

    Use [Parallel] operations such as [psum], [pmean] and [all_gather] in the function to
    communicate across all replicas. [Parallel.Group] scopes these operations and block
    exchanges to one [Mesh.Axis.t]. All processes must run the same computations in the
    same order.

    Device results can be passed directly to the next step. The donation selector is
    applied to each packed input and must choose the same positions. See [Fox_jit.pmap]
    for placement, capture and index checking rules. *)
val pmap
  :  client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, _, _, _) Fn.descriptor
  -> 'a iarray
  -> 'b iarray

(** Run a local function on explicitly sharded inputs. [mesh] covers the whole client.
    [input] and [output] describe each leaf's global shape and per-axis placement. The
    [let%fox] contracts refer to local tensors, including any padding.

    As with [pmap], pass one input per local device in client order. Fox checks the mesh,
    tree structure, data types and local shapes before launching. The caller supplies the
    local slices, writes all communication with [Parallel] and [Parallel.Group], and
    ensures replicas of the same logical slice agree. No automatic data movement or
    comparison of replicas is implied by the layout. *)
val shard_map
  :  client:Openxla.Client.t
  -> mesh:Mesh.t
  -> input:Sharding.Tree.t
  -> output:Sharding.Tree.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ('a -> 'b, _, _, _) Fn.descriptor
  -> 'a iarray
  -> 'b iarray

(** The original arguments followed by [~tangents] with the input structure. Returns
    [(~value, ~tangent)], both with the output structure. The singular result label names
    the entire tangent tree and leaves the input [tangents] binding in scope. *)
val jvp
  :  ('a -> 'b, ('a, 'b, _, 'jvp, _) Fn.calls, _, _) Fn.descriptor
  -> ('a * 'a -> value:'b * tangent:'b, 'jvp) Fn.with_call

(** The original arguments followed by [~cotangents] with the output structure. Returns
    [(~value, ~cotangent)], with the cotangent structured like the input. *)
val vjp
  :  ('a -> 'b, ('a, 'b, _, _, 'vjp) Fn.calls, _, _) Fn.descriptor
  -> ('a * 'b -> value:'b * cotangent:'a, 'vjp) Fn.with_call

(** Keeps the arguments and labels of the original [let%fox] declaration. Returns
    [(~value, ~gradient)], the float scalar result and the gradient of every explicit
    input. To hold a value fixed, capture it in a local [let%fox] binding. *)
val grad_and_value
  :  ('a -> Value.t, _, 'grad, 'both) Fn.descriptor
  -> ('a -> value:Value.t * gradient:'a, 'both, 'grad, 'both) Fn.descriptor

(** Like [grad_and_value], returning only the gradient with the input's structure. *)
val grad
  :  ('a -> Value.t, _, 'grad, 'both) Fn.descriptor
  -> ('a -> 'a, 'grad, 'grad, 'both) Fn.descriptor

(** Tensor control flow inside a Fox function. Use the outer [scan] and [cond] launchers
    to compile and run stand-alone computations. *)
module Control : sig
  (** [cond ~on_true ~on_false ~predicate] keeps the labels and currying of the branches.
      Both output trees must have matching shapes and types. The scalar Bool selects which
      branch runs, including its checks and derivative. Inside [pmap], place collective
      operations outside the branches so replicas cannot diverge. *)
  val cond
    :  on_true:('a -> 'b, ('a, 'b, 'calls, _, _) Fn.calls, _, _) Fn.descriptor
    -> on_false:('a -> 'b, ('a, 'b, 'calls, _, _) Fn.calls, _, _) Fn.descriptor
    -> predicate:Value.t
    -> 'calls

  (** [scan step ~init inputs] runs [step ~carry ~input] over the leading axis shared by
      all input leaves. Use [~output:()] to omit the output stack. The carry keeps its
      tree, shapes and types. Use the usual [let%fox] pair encoding with the carry first
      in both the argument and result. Fox checks the order when tracing the step.

      A reverse scan consumes both final-carry and per-step output cotangents. Gradients
      of captured weights sum over iterations. With [scan (remat step)] each iteration can
      replay intermediates from the saved carry and input slice, including custom VJP
      residuals. Fox retains required collective results. *)
  val scan
    :  ((carry:'a * input:'b) -> carry:'a * output:'c, _, _, _) Fn.descriptor
    -> init:'a
    -> 'b
    -> carry:'a * outputs:'c
end

(** Compile a data-dependent branch. Each branch receives the same arguments, with labels
    and currying preserved. The scalar Bool predicate is a runtime input. Both contracts
    are checked when tracing. Only the selected branch executes and contributes index
    checks. Pass [~check_indices:false] to clamp invalid indices without raising. [cond]
    always waits for the selected branch to finish before returning. *)
val cond
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Fox_jit.Transfers.t
  -> on_true:('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> on_false:('a -> 'b, ('a, 'b, 'call, _, _) Fn.calls, _, _) Fn.descriptor
  -> unit
  -> predicate:Value.t
  -> 'call

(** [scan step] compiles a loop over the first tensor axis. [step ~carry ~input] returns
    the next [~carry] and one [~output] slice. The compiled function returns the final
    [~carry] and all stacked [~outputs]. Like [jit] and [cond], this runs at the outermost
    level. For a hand-written step, the input spec must encode the carry first and the
    input slice second. The step's carry contract checks [init] at trace time. Index
    checks cover every executed iteration unless [~check_indices:false] is supplied.
    Invalid indices still clamp. [scan] always waits for the loop to finish before
    returning. *)
val scan
  :  ?client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?result:[ `Host | `Device ]
  -> ?transfers:Fox_jit.Transfers.t
  -> ((carry:'a * input:Value.t) -> carry:'a * output:Value.t, _, _, _) Fn.descriptor
  -> init:'a
  -> Value.t
  -> carry:'a * outputs:Value.t

(** Compile one loop across all devices. Each local replica supplies an initial carry and
    a tree of stacked inputs. All input leaves must agree on the leading axis. [step]
    receives one slice of each input, and may use [Parallel] collectives. The carry keeps
    its tree, shapes and types. The output tree gains a leading axis for the steps. Use
    [output:unit] when only the final carry is needed.

    Placement, dispatch and capture rules follow [pmap]. Only the initial carry may be
    donated. A run containing dynamic index checks waits for one shared validity flag at
    the end of the loop. *)
val pmap_scan
  :  client:Openxla.Client.t
  -> ?print_hlo:bool
  -> ?check_indices:bool
  -> ?dispatch:[ `Blocking | `Async ]
  -> ?result:[ `Host | `Device ]
  -> ?donate:('a -> Value.t list)
  -> ?transfers:Fox_jit.Transfers.t
  -> ((carry:'a * input:'b) -> carry:'a * output:'c, _, _, _) Fn.descriptor
  -> (init:'a * inputs:'b) iarray
  -> (carry:'a * outputs:'c) iarray

(** Stack host examples into one batch. Each tensor gets a new leading axis in input
    order. Supply a nonempty array of identically structured host values. Corresponding
    leaves must agree in shape and type. For example, a batch of records containing tokens
    and learning rates can serve as the [inputs] to one [pmap_scan] replica. This host
    operation runs outside tracing and rejects device buffers. *)
val stack_host : (module Treeable.S with type t = 'a) -> 'a iarray -> 'a
