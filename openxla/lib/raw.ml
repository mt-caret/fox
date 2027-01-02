open! Base
open! Ox_kernel

(* [%c.alloc] roots the interpolated OCaml arguments until CAMLreturn. Numeric scalar
   inputs have separate native and bytecode entry points below. *)
type client : value mod contended portable

type distributed =
  { coordinator_address : string
  ; process_id : int
  ; num_processes : int
  ; timeout_seconds : int
  }

type buffer_slot : value mod contended portable
type buffer_memory : value non_float mod contended portable

(* [read_arguments] reads the slot from the first field. A handle can relinquish its
   reference to the accounting block independently of the other owners. *)
type buffer_handle =
  { slot : buffer_slot
  ; mutable memory : buffer_memory or_null [@atomic]
  }

(* Each upload, retain or execution result has its own slot. The unboxed wrapper gives the
   slot a unique OCaml owner. The PPX's boxed primitives return ordinary values. *)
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

[%%c
  {|
#include "interop.h"
#include <caml/float32.h>

/* Arguments to a blocking call must already be stable C pointers or scalars.
   Capture a native error before reacquiring the runtime and running signals. */
#define BLOCKING_CALL(call) do { \
  char error[4096]; \
  caml_enter_blocking_section(); \
  int status = (call); \
  save_error(status, error, sizeof(error)); \
  caml_leave_blocking_section(); \
  if (status) raise_error(error); \
} while (0)
|}]

let load path =
  [%c.alloc
    {|
    if (strlen(String_val(%{path:string value})) != caml_string_length(%{path}))
      caml_invalid_argument("Openxla: library path contains NUL");
    ensure_backend(String_val(%{path}));
  |}]
;;

let client count =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ensure_backend(NULL);
    result = allocate_handle(OX_CLIENT, 1024 * 1024);
    struct handle *owner = Handle(result);
    intnat n = Long_val(%{count:int value});
    if (n < 0 || n > INT_MAX) caml_invalid_argument("Openxla: invalid CPU device count");
    BLOCKING_CALL(api->client_create((int)n, &owner->pointer));
    CAMLreturn(result);
  |}
     : client value)]
;;

let gpu path (devices @ local) fraction preallocate ~distributed =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ensure_backend(NULL);
    int reserve = Bool_val(%{preallocate:bool value});
    float limit = Double_val(%{fraction:float value});
    if (!(limit > 0 && limit <= 1)) caml_invalid_argument("Openxla: invalid GPU memory fraction");
    char plugin[PATH_MAX];
    resolve_plugin(%{path:string value}, plugin);
    char address[PATH_MAX];
    ox_distributed config;
    const ox_distributed *cluster = NULL;
    value optional = %{distributed:distributed option value};
    if (Is_block(optional)) {
      value options = Field(optional, 0);
      value text = Field(options, 0);
      if (caml_string_length(text) >= sizeof(address))
        caml_invalid_argument("Openxla: coordinator address too long");
      strcpy(address, String_val(text));
      config.coordinator_address = address;
      config.process_id = Int_val(Field(options, 1));
      config.num_processes = Int_val(Field(options, 2));
      config.timeout_seconds = Int_val(Field(options, 3));
      cluster = &config;
    }
    result = allocate_handle(OX_CLIENT, 1024 * 1024);
    struct handle *owner = Handle(result);
    int count;
    int64_t *ordinals = gpu_ordinals(%{devices:int iarray local_value}, &count);
    char error[4096];
    caml_enter_blocking_section();
    int status = api->gpu_create(plugin, ordinals, count, limit, reserve, cluster, &owner->pointer);
    save_error(status, error, sizeof(error));
    free(ordinals);
    caml_leave_blocking_section();
    if (status) raise_error(error);
    CAMLreturn(result);
  |}
     : client value)]
;;

let plugin ~name ~path =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ensure_backend(NULL);
    value name_val = %{name:string value};
    value path_val = %{path:string value};
    if (caml_string_length(name_val) == 0 ||
        caml_string_length(name_val) >= 256 ||
        strlen(String_val(name_val)) != caml_string_length(name_val))
      caml_invalid_argument("Openxla: invalid PJRT plugin name");
    if (caml_string_length(path_val) == 0 ||
        caml_string_length(path_val) >= PATH_MAX ||
        strlen(String_val(path_val)) != caml_string_length(path_val))
      caml_invalid_argument("Openxla: invalid PJRT plugin path");
    char plugin_name[256], plugin_path[PATH_MAX], canonical[PATH_MAX];
    strcpy(plugin_name, String_val(name_val));
    strcpy(plugin_path, String_val(path_val));
    if (strchr(plugin_path, '/') && realpath(plugin_path, canonical))
      strcpy(plugin_path, canonical);
    result = allocate_handle(OX_CLIENT, 1024 * 1024);
    struct handle *owner = Handle(result);
    BLOCKING_CALL(api->plugin_create(plugin_name, plugin_path, &owner->pointer));
    CAMLreturn(result);
  |}
     : client value)]
;;

let shutdown client =
  [%c.alloc
    {|
    void *c = get_handle(%{client:client value}, OX_CLIENT);
    BLOCKING_CALL(api->client_shutdown(c));
  |}]
;;

let client_info client =
  [%c.alloc
    ({|
    CAMLlocal3(result, platform_value, device_value);
    char platform[256], device[256];
    check(api->client_info(get_handle(%{client:client value}, OX_CLIENT),
                           platform, device, sizeof(platform)));
    platform_value = caml_copy_string(platform);
    device_value = caml_copy_string(device);
    result = caml_alloc_tuple(2);
    Store_field(result, 0, platform_value);
    Store_field(result, 1, device_value);
    CAMLreturn(result);
  |}
     : (string * string) value)]
;;

let cuda_capability client =
  [%c.alloc
    ({|
    char capability[32];
    check(api->client_cuda_capability(get_handle(%{client:client value}, OX_CLIENT),
                                       capability, sizeof(capability)));
    CAMLreturn(caml_copy_string(capability));
  |}
     : string value)]
;;

let device_count client ~local_only =
  [%c.alloc
    ({|
    int count;
    check(api->client_device_count(get_handle(%{client:client value}, OX_CLIENT),
                                    Bool_val(%{local_only:bool value}), &count));
    CAMLreturn(Val_int(count));
  |}
     : int value)]
;;

let process_index client =
  [%c.alloc
    ({|
    int index;
    check(api->client_process_index(get_handle(%{client:client value}, OX_CLIENT), &index));
    CAMLreturn(Val_int(index));
  |}
     : int value)]
;;

let element_type kind =
  [%c.alloc
    ({|
    CAMLreturn(Val_int(element_type(Caml_ba_kind_val(%{kind:('a, 'b) Bigarray.kind value}))));
  |}
     : int value)]
;;

let bytes_in_use client =
  [%c.alloc
    ({|
    int64_t bytes;
    check(api->client_bytes_in_use(get_handle(%{client:client value}, OX_CLIENT), &bytes));
    CAMLreturn(caml_copy_int64(bytes));
  |}
     : int64 value)]
;;

let buffer_memory slot =
  [%c.alloc
    ({|
    ox_shape shape;
    check(api->buffer_shape(get_handle(%{slot:buffer_slot value}, OX_BUFFER), &shape));
    CAMLreturn(allocate_buffer_memory(shape_bytes(&shape)));
  |}
     : buffer_memory value)]
;;

let release_memory memory =
  [%c.alloc {|
    free_buffer_memory(%{memory:buffer_memory value});
  |}]
;;

let upload client ~device (array @ local) bf16_bits =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ox_shape shape;
    size_t bytes = input_shape(%{array:('a, 'b) host local_value}, %{bf16_bits:bool value}, &shape);
    result = allocate_handle(OX_BUFFER, 0);
    void *c = get_handle(%{client:client value}, OX_CLIENT);
    void *data = Caml_ba_data_val(%{array});
    struct handle *owner = Handle(result);
    intnat index = Long_val(%{device:int value});
    if (index < 0 || index > INT_MAX) caml_invalid_argument("Openxla: invalid local device");
    BLOCKING_CALL(api->buffer_create(c, (int)index, &shape, data, bytes, &owner->pointer));
    CAMLreturn(result);
  |}
     : buffer_slot value)]
;;

let buffer client ~device (array @ local) bf16_bits =
  let slot = upload client ~device array bf16_bits in
  { slot; memory = This (buffer_memory slot) }
;;

let buffer_device (buffer @ local) =
  [%c.alloc
    ({|
    int device;
    check(api->buffer_device(get_buffer(%{buffer:buffer local_value}), &device));
    CAMLreturn(Val_int(device));
  |}
     : int value)]
;;

let retain_slot (buffer @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    result = allocate_handle(OX_BUFFER, 0);
    check(api->buffer_retain(get_buffer(%{buffer:buffer local_value}),
                             &Handle(result)->pointer));
    CAMLreturn(result);
  |}
     : buffer_slot value)]
;;

let buffer_retain (buffer @ local) =
  let memory = buffer.handle.memory in
  let slot = retain_slot buffer in
  { slot; memory }
;;

let release_slot_with_memory (buffer @ local) (memory @ local) =
  [%c.alloc
    {|
    void *slot = get_buffer(%{buffer:buffer local_value});
    int last = api->buffer_reference_count(slot) == 1;
    api->buffer_release(slot);
    if (last) free_buffer_memory(%{memory:buffer_memory local_value});
  |}]
;;

let release_slot (buffer @ local) =
  [%c.alloc {|
    api->buffer_release(get_buffer(%{buffer:buffer local_value}));
  |}]
;;

let buffer_release (buffer @ local) =
  let memory = buffer.handle.memory in
  buffer.handle.memory <- Null;
  match memory with
  | This mem -> release_slot_with_memory buffer mem
  | Null -> release_slot buffer
;;

let buffer_reference_count (buffer @ local) =
  [%c.alloc
    ({|
    CAMLreturn(Val_long(api->buffer_reference_count(
        get_buffer(%{buffer:buffer local_value}))));
  |}
     : int value)]
;;

let donated_parameter (slot @ local) =
  [%c.alloc
    ({|
    int parameter;
    check(api->buffer_donated_parameter(
        get_handle(%{slot:buffer_slot local_value}, OX_BUFFER), &parameter));
    CAMLreturn(Val_long(parameter));
  |}
     : int value)]
;;

let buffer_donated_parameter (buffer @ local) = donated_parameter buffer.handle.slot

let buffer_shape (buffer @ local) =
  [%c.alloc
    ({|
    ox_shape shape;
    check(api->buffer_shape(get_buffer(%{buffer:buffer local_value}), &shape));
    CAMLreturn(export_shape(&shape));
  |}
     : shape value)]
;;

let buffer_await_ready (buffer @ local) =
  [%c.alloc
    {|
    void *b = get_buffer(%{buffer:buffer local_value});
    BLOCKING_CALL(api->buffer_await_ready(b));
  |}]
;;

let buffer_copy (buffer @ local) (array @ local) bf16_bits =
  [%c.alloc
    {|
    ox_shape expected, actual;
    void *b = get_buffer(%{buffer:buffer local_value});
    check(api->buffer_shape(b, &expected));
    bigarray_shape(%{array:('a, 'b) host local_value}, Bool_val(%{bf16_bits:bool value}), &actual);
    if (expected.dtype != actual.dtype || expected.rank != actual.rank ||
        memcmp(expected.dims, actual.dims, expected.rank * sizeof(int64_t)) != 0)
      caml_invalid_argument("Openxla: destination shape or kind does not match buffer");
    void *data = Caml_ba_data_val(%{array});
    size_t bytes = caml_ba_byte_size(Caml_ba_array_val(%{array}));
    BLOCKING_CALL(api->buffer_copy(b, data, bytes));
  |}]
;;

let builder name =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ensure_backend(NULL);
    result = allocate_handle(OX_BUILDER, 65536);
    check(api->builder_create(String_val(%{name:string value}), &Handle(result)->pointer));
    CAMLreturn(result);
  |}
     : builder value)]
;;

let parameter builder dtype (dims @ local) index name =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ox_shape shape = {.dtype = Int_val(%{dtype:int value})};
    shape.rank = dimensions(%{dims:int iarray local_value}, shape.dims);
    result = allocate_handle(OX_OP, 1024);
    check(api->parameter(get_handle(%{builder:builder value}, OX_BUILDER),
                         Long_val(%{index:int value}), &shape, String_val(%{name:string value}),
                         &Handle(result)->pointer));
    CAMLreturn(result);
  |}
     : op value)]
;;

let constant builder (array @ local) bf16_bits =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    ox_shape shape;
    size_t bytes = input_shape(%{array:('a, 'b) host local_value}, %{bf16_bits:bool value}, &shape);
    result = allocate_handle(OX_OP, bytes + 1024);
    check(api->constant(get_handle(%{builder:builder value}, OX_BUILDER), &shape,
                        Caml_ba_data_val(%{array}), bytes, &Handle(result)->pointer));
    CAMLreturn(result);
  |}
     : op value)]
;;

[%%c
  {|
/* The adapter copies a constant synchronously. Keep the payload on the C stack. */
static value scalar_constant(value builder, int dtype, const void *data) {
  CAMLparam1(builder);
  CAMLlocal1(result);
  ox_shape shape = {.dtype = dtype, .rank = 0};
  size_t bytes = ox_width(dtype);
  result = allocate_handle(OX_OP, bytes + 1024);
  check(api->constant(get_handle(builder, OX_BUILDER), &shape, data, bytes,
                      &Handle(result)->pointer));
  CAMLreturn(result);
}

/* The bytecode interpreter passes boxed values. Extract the number before
   scalar_constant roots the builder and allocates the result handle. */
#define SCALAR(name, type, dtype, unpack) \
  CAMLprim value caml_openxla_scalar_##name(value builder, type x) { \
    return scalar_constant(builder, dtype, &x); \
  } \
  CAMLprim value caml_openxla_scalar_##name##_bytecode(value builder, value x) { \
    return caml_openxla_scalar_##name(builder, unpack(x)); \
  }

SCALAR(f32, float, OX_F32, Float32_val)
SCALAR(f64, double, OX_F64, Double_val)
SCALAR(s32, int32_t, OX_S32, Int32_val)
SCALAR(s64, int64_t, OX_S64, Int64_val)
#undef SCALAR

#define OP(x) get_handle((x), OX_OP)

/* Install a GC owner before entering the adapter, including on error paths. */
#define RETURN_OP(field, ...) do { \
  CAMLlocal1(result); \
  result = allocate_handle(OX_OP, 1024); \
  check(api->field(__VA_ARGS__, &Handle(result)->pointer)); \
  CAMLreturn(result); \
} while (0)

/* Install all OCaml owners before asking the adapter for a tuple of results. */
static value allocate_ops(mlsize_t count) {
  CAMLparam0();
  CAMLlocal2(outputs, item);
  outputs = caml_alloc_tuple(count);
  for (mlsize_t i = 0; i < count; ++i) {
    item = allocate_handle(OX_OP, 1024);
    Store_field(outputs, i, item);
  }
  CAMLreturn(outputs);
}

/* Validate handles before allocating native storage for inputs and outputs. */
static void **tuple_storage(value left, value right, mlsize_t count) {
  mlsize_t n = Wosize_val(left), m = Wosize_val(right);
  for (mlsize_t i = 0; i < n; ++i) (void)OP(Field(left, i));
  for (mlsize_t i = 0; i < m; ++i) (void)OP(Field(right, i));
  void **args = malloc((n + m + count) * sizeof(void *));
  if (!args) caml_raise_out_of_memory();
  for (mlsize_t i = 0; i < n; ++i) args[i] = OP(Field(left, i));
  for (mlsize_t i = 0; i < m; ++i) args[n + i] = OP(Field(right, i));
  return args;
}

static void copy_aliases(value aliases, ox_alias *out) {
  for (mlsize_t i = 0; i < Wosize_val(aliases); ++i) {
    value pair = Field(aliases, i);
    out[i].parameter = Long_val(Field(pair, 0));
    out[i].output = Long_val(Field(pair, 1));
  }
}

static void finish_tuple(int status, void **args, void **out, value outputs) {
  if (!status) {
    for (mlsize_t i = 0; i < Wosize_val(outputs); ++i) Handle(Field(outputs, i))->pointer = out[i];
  }
  free(args);
  check(status);
}

/* For a while node, first is the condition, second is the body, and left is
   the state. Conditional branches each get their own flat argument list. */
static value control_flow(value predicate, value first, value left, value second, value right) {
  CAMLparam5(predicate, first, left, second, right);
  CAMLlocal1(outputs);
  mlsize_t n = Wosize_val(left), m = Wosize_val(right);
  if (n > INT_MAX || m > INT_MAX) caml_invalid_argument("Openxla: too many operands");
  void *a = get_handle(first, OX_COMPUTATION);
  void *b = get_handle(second, OX_COMPUTATION);
  void *p = predicate == Val_unit ? NULL : OP(predicate);
  int count = (int)n;
  if (p) check(api->tuple_size(a, &count));
  if (count < 1) caml_invalid_argument("Openxla: empty control-flow results");
  outputs = allocate_ops(count);
  void **args = tuple_storage(left, right, count);
  void **out = args + n + m;
  int status;
  if (p) {
    ox_branch yes = {a, args, (int)n}, no = {b, args + n, (int)m};
    status = api->conditional(p, &yes, &no, count, out);
  } else {
    ox_branch body = {b, args, (int)n};
    status = api->while_loop(a, &body, out);
  }
  finish_tuple(status, args, out, outputs);
  CAMLreturn(outputs);
}

static value axis_op(int (*field)(void *, int, const int64_t *, void **),
                     value operand, value axes) {
  CAMLparam2(operand, axes);
  CAMLlocal1(result);
  int64_t dims[OX_MAX_RANK];
  int count = dimensions(axes, dims);
  result = allocate_handle(OX_OP, 1024);
  check(field(OP(operand), count, dims, &Handle(result)->pointer));
  CAMLreturn(result);
}
|}]

(* ppx_c_bindings generates only a native primitive for an unboxed argument. Name both
   entry points explicitly to keep bytecode support. *)
external scalar_f32
  :  builder
  -> f32
  -> op
  @@ portable
  = "caml_openxla_scalar_f32_bytecode" "caml_openxla_scalar_f32"

external scalar_f64
  :  builder
  -> f64
  -> op
  @@ portable
  = "caml_openxla_scalar_f64_bytecode" "caml_openxla_scalar_f64"

external scalar_s32
  :  builder
  -> i32
  -> op
  @@ portable
  = "caml_openxla_scalar_s32_bytecode" "caml_openxla_scalar_s32"

external scalar_s64
  :  builder
  -> i64
  -> op
  @@ portable
  = "caml_openxla_scalar_s64_bytecode" "caml_openxla_scalar_s64"

let scalar_pred builder x =
  [%c.alloc
    ({|
    uint8_t n = Bool_val(%{x:bool value});
    CAMLreturn(scalar_constant(%{builder:builder value}, OX_PRED, &n));
  |}
     : op value)]
;;

let binary operation lhs rhs =
  [%c.alloc
    ({|
    RETURN_OP(binary, Int_val(%{operation:int value}), OP(%{lhs:op value}), OP(%{rhs:op value}));
  |}
     : op value)]
;;

let dot ~precision ~batched ~f32_output lhs rhs =
  [%c.alloc
    ({|
    RETURN_OP(dot, Int_val(%{precision:int value}), Bool_val(%{batched:bool value}),
              Bool_val(%{f32_output:bool value}), OP(%{lhs:op value}), OP(%{rhs:op value}));
  |}
     : op value)]
;;

let ragged_dot ~mode ~sizes ~lhs ~rhs =
  [%c.alloc
    ({|
    RETURN_OP(ragged_dot, Int_val(%{mode:int value}), OP(%{sizes:op value}),
              OP(%{lhs:op value}), OP(%{rhs:op value}));
  |}
     : op value)]
;;

let nvfp4_dot ~lhs ~rhs ~lhs_scales ~rhs_scales ~scale =
  [%c.alloc
    ({|
    RETURN_OP(nvfp4_dot, OP(%{lhs:op value}), OP(%{rhs:op value}),
              OP(%{lhs_scales:op value}), OP(%{rhs_scales:op value}),
              OP(%{scale:op value}));
  |}
     : op value)]
;;

let packed_nvfp4_dot ~lhs ~rhs ~lhs_scales ~rhs_scales ~scale =
  [%c.alloc
    ({|
    RETURN_OP(packed_nvfp4_dot, OP(%{lhs:op value}), OP(%{rhs:op value}),
              OP(%{lhs_scales:op value}), OP(%{rhs_scales:op value}),
              OP(%{scale:op value}));
  |}
     : op value)]
;;

let cudnn_attention ~window ~backward ~rate (operands @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(outputs);
    int backward = Bool_val(%{backward:bool value});
    int count = backward ? 1 : 2;
    mlsize_t n = Wosize_val(%{operands:op iarray local_value});
    if (n > INT_MAX) caml_invalid_argument("Openxla: too many attention operands");
    outputs = allocate_ops(count);
    void **args = tuple_storage(%{operands}, Atom(0), count);
    void **out = args + n;
    int status = api->cudnn_attention(Long_val(%{window:int value}),
                                       Double_val(%{rate:float value}), backward, args, n, out);
    finish_tuple(status, args, out, outputs);
    CAMLreturn(outputs);
  |}
     : op iarray value)]
;;

let separate_attention ~window ~slots_per_row (operands @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(outputs);
    mlsize_t n = Wosize_val(%{operands:op iarray local_value});
    int64_t slots = Long_val(%{slots_per_row:int value});
    mlsize_t mask = slots != 0;
    if (n != 3 + mask && n != 6 + mask && !(n == 1 && mask))
      caml_invalid_argument("Openxla: invalid separate attention operands");
    int count = n == 3 + mask ? 2 : 3;
    outputs = allocate_ops(count);
    void **args = tuple_storage(%{operands}, Atom(0), count);
    void **out = args + n;
    int status = api->separate_attention(Long_val(%{window:int value}), slots, args, n, out);
    finish_tuple(status, args, out, outputs);
    CAMLreturn(outputs);
  |}
     : op iarray value)]
;;

let unary operation operand =
  [%c.alloc
    ({|
    RETURN_OP(unary, Int_val(%{operation:int value}), OP(%{operand:op value}));
  |}
     : op value)]
;;

let triton_call config (operands @ local) (result_shapes @ local) (aliases @ local) =
  [%c.alloc
    ({|
    CAMLlocal2(outputs, storage);
    mlsize_t n = Wosize_val(%{operands:op iarray local_value});
    mlsize_t k = Wosize_val(%{result_shapes:shape iarray local_value});
    mlsize_t pairs = Wosize_val(%{aliases:alias iarray local_value});
    if (n == 0 || k == 0 || n > INT_MAX || k > INT_MAX)
      caml_invalid_argument("Openxla: invalid Triton kernel arity");
    if (pairs > k) caml_invalid_argument("Openxla: more aliases than outputs");
    /* Own temporary storage in the OCaml heap in case validation raises.
       Take its address after the last allocation. */
    outputs = allocate_ops(k);
    storage = caml_alloc_string(k * sizeof(ox_shape) + pairs * sizeof(ox_alias));
    ox_shape *shapes = (ox_shape *)Bytes_val(storage);
    ox_alias *mapping = (ox_alias *)(shapes + k);
    copy_aliases(%{aliases}, mapping);
    for (mlsize_t i = 0; i < k; ++i) {
      value shape = Field(%{result_shapes}, i);
      shapes[i].dtype = Int_val(Field(shape, 0));
      shapes[i].rank = dimensions(Field(shape, 1), shapes[i].dims);
    }
    void **args = tuple_storage(%{operands}, Atom(0), k);
    void **out = args + n;
    int status = api->triton_call(String_val(%{config:string value}), args, (int)n,
                                  shapes, (int)k, mapping, (int)pairs, out);
    finish_tuple(status, args, out, outputs);
    CAMLreturn(outputs);
  |}
     : op iarray value)]
;;

let optimization_barrier_many (operands @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(outputs);
    mlsize_t count = Wosize_val(%{operands:op iarray local_value});
    if (count == 0) CAMLreturn(Atom(0));
    if (count > INT_MAX) caml_invalid_argument("Openxla: too many barrier operands");
    outputs = allocate_ops(count);
    void **args = tuple_storage(%{operands}, Atom(0), count);
    void **out = args + count;
    int status = api->optimization_barrier_many(args, (int)count, out);
    finish_tuple(status, args, out, outputs);
    CAMLreturn(outputs);
  |}
     : op iarray value)]
;;

let select mask on_true on_false =
  [%c.alloc
    ({|
    RETURN_OP(select, OP(%{mask:op value}), OP(%{on_true:op value}), OP(%{on_false:op value}));
  |}
     : op value)]
;;

let slice operand (starts @ local) (limits @ local) (strides @ local) =
  [%c.alloc
    ({|
    int64_t start[OX_MAX_RANK], limit[OX_MAX_RANK], stride[OX_MAX_RANK];
    int rank = dimensions(%{starts:int iarray local_value}, start);
    if (dimensions(%{limits:int iarray local_value}, limit) != rank ||
        dimensions(%{strides:int iarray local_value}, stride) != rank)
      caml_invalid_argument("Openxla: slice arrays must have equal lengths");
    RETURN_OP(slice, OP(%{operand:op value}), rank, start, limit, stride);
  |}
     : op value)]
;;

let dynamic_update_slice operand update (starts @ local) =
  [%c.alloc
    ({|
    mlsize_t count = Wosize_val(%{starts:op iarray local_value});
    if (count > OX_MAX_RANK) caml_invalid_argument("Openxla: too many slice starts");
    void *indices[OX_MAX_RANK];
    for (mlsize_t i = 0; i < count; ++i) indices[i] = OP(Field(%{starts}, i));
    RETURN_OP(dynamic_update_slice, OP(%{operand:op value}), OP(%{update:op value}),
              indices, (int)count);
  |}
     : op value)]
;;

let replica_id builder =
  [%c.alloc
    ({|
    RETURN_OP(replica_id, get_handle(%{builder:builder value}, OX_BUILDER));
  |}
     : op value)]
;;

(* Keep the bytecode primitive within its five-argument limit. *)
type collective_axes = axis:int * concat_axis:int

let collective operation operand ~axis ~concat_axis ~replicas ~members =
  let axes = stack_ (~axis, ~concat_axis) in
  [%c.alloc
    ({|
    CAMLlocal1(result);
    mlsize_t rows = Wosize_val(%{members:int iarray iarray value});
    int total = Int_val(%{replicas:int value});
    int size = rows ? total / (int)rows : total;
    result = allocate_handle(OX_OP, 1024);
    void *input = OP(%{operand:op value});
    int64_t *ids = NULL;
    if (rows) {
      if (size <= 0 || rows * size != (mlsize_t)total)
        caml_invalid_argument("Openxla: inconsistent replica groups");
      for (mlsize_t g = 0; g < rows; ++g)
        if (Wosize_val(Field(%{members}, g)) != (mlsize_t)size)
          caml_invalid_argument("Openxla: inconsistent replica group size");
      ids = malloc(total * sizeof(int64_t));
      if (!ids) caml_raise_out_of_memory();
      for (mlsize_t g = 0; g < rows; ++g)
        for (int i = 0; i < size; ++i)
          ids[g * size + i] = Long_val(Field(Field(%{members}, g), i));
    }
    ox_replica_groups groups = {.replicas = total, .group_size = size, .members = ids};
    int status = api->collective(Int_val(%{operation:collective value}), input,
                                 Int_val(Field(%{axes:collective_axes local_value}, 0)),
                                 Int_val(Field(%{axes}, 1)),
                                 &groups, &Handle(result)->pointer);
    free(ids);
    check(status);
    CAMLreturn(result);
  |}
     : op value)]
;;

let collective_permute operand ~(targets @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    mlsize_t count = Wosize_val(%{targets:int option iarray local_value});
    if (!count || count > INT_MAX) caml_invalid_argument("Openxla: invalid replica count");
    result = allocate_handle(OX_OP, 1024);
    void *input = OP(%{operand:op value});
    int64_t *ids = malloc(count * sizeof(int64_t));
    if (!ids) caml_raise_out_of_memory();
    for (mlsize_t i = 0; i < count; ++i) {
      value target = Field(%{targets}, i);
      ids[i] = Is_block(target) ? Long_val(Field(target, 0)) : INT64_MIN;
    }
    int status = api->collective_permute(input, ids, count, &Handle(result)->pointer);
    free(ids);
    check(status);
    CAMLreturn(result);
  |}
     : op value)]
;;

let iota builder dtype (dims @ local) axis =
  [%c.alloc
    ({|
    ox_shape shape = {.dtype = Int_val(%{dtype:int value})};
    shape.rank = dimensions(%{dims:int iarray local_value}, shape.dims);
    RETURN_OP(iota, get_handle(%{builder:builder value}, OX_BUILDER), &shape,
              Int_val(%{axis:int value}));
  |}
     : op value)]
;;

let argsort operand axis descending =
  [%c.alloc
    ({|
    RETURN_OP(argsort, OP(%{operand:op value}), Int_val(%{axis:int value}),
              Bool_val(%{descending:bool value}));
  |}
     : op value)]
;;

let gather operand axis indices =
  [%c.alloc
    ({|
    RETURN_OP(gather, OP(%{operand:op value}), Int_val(%{axis:int value}), OP(%{indices:op value}));
  |}
     : op value)]
;;

let index_add operand axis indices updates =
  [%c.alloc
    ({|
    RETURN_OP(index_add, OP(%{operand:op value}), Int_val(%{axis:int value}),
              OP(%{indices:op value}), OP(%{updates:op value}));
  |}
     : op value)]
;;

let concatenate (operands @ local) axis =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    mlsize_t count = Wosize_val(%{operands:op iarray local_value});
    if (count < 1 || count > INT_MAX) caml_invalid_argument("Openxla: invalid operand count");
    result = allocate_handle(OX_OP, 1024);
    for (mlsize_t i = 0; i < count; ++i) (void)OP(Field(%{operands}, i));
    void **values = malloc(count * sizeof(void *));
    if (!values) caml_raise_out_of_memory();
    for (mlsize_t i = 0; i < count; ++i) values[i] = OP(Field(%{operands}, i));
    int status = api->concatenate(values, count, Int_val(%{axis:int value}), &Handle(result)->pointer);
    free(values);
    check(status);
    CAMLreturn(result);
  |}
     : op value)]
;;

let reshape operand (dims @ local) =
  [%c.alloc
    ({|
    CAMLreturn(axis_op(api->reshape, %{operand:op value}, %{dims:int iarray local_value}));
  |}
     : op value)]
;;

let transpose operand (axes @ local) =
  [%c.alloc
    ({|
    CAMLreturn(axis_op(api->transpose, %{operand:op value}, %{axes:int iarray local_value}));
  |}
     : op value)]
;;

let reduce operation operand (axes @ local) =
  [%c.alloc
    ({|
    int64_t dims[OX_MAX_RANK];
    int count = dimensions(%{axes:int iarray local_value}, dims);
    RETURN_OP(reduce, Int_val(%{operation:int value}), OP(%{operand:op value}), count, dims);
  |}
     : op value)]
;;

let broadcast operand (dims @ local) (axes @ local) =
  [%c.alloc
    ({|
    int64_t shape[OX_MAX_RANK], mapping[OX_MAX_RANK];
    int rank = dimensions(%{dims:int iarray local_value}, shape);
    int count = dimensions(%{axes:int iarray local_value}, mapping);
    RETURN_OP(broadcast, OP(%{operand:op value}), rank, shape, count, mapping);
  |}
     : op value)]
;;

let bitcast operand dtype =
  [%c.alloc
    ({|
    RETURN_OP(bitcast, OP(%{operand:op value}), Int_val(%{dtype:int value}));
  |}
     : op value)]
;;

let convert operand dtype =
  [%c.alloc
    ({|
    RETURN_OP(convert, OP(%{operand:op value}), Int_val(%{dtype:int value}));
  |}
     : op value)]
;;

let op_shape (operand @ local) =
  [%c.alloc
    ({|
    ox_shape shape;
    check(api->op_shape(OP(%{operand:op local_value}), &shape));
    CAMLreturn(export_shape(&shape));
  |}
     : shape value)]
;;

let computation (roots @ local) tuple (aliases @ local) =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    mlsize_t count = Wosize_val(%{roots:op iarray local_value});
    mlsize_t pairs = Wosize_val(%{aliases:alias iarray local_value});
    if (count < 1 || count > INT_MAX) caml_invalid_argument("Openxla: invalid root count");
    if (pairs > count) caml_invalid_argument("Openxla: more aliases than outputs");
    result = allocate_handle(OX_COMPUTATION, 1024 * 1024);
    /* Validate before allocating C storage, so exceptions cannot leak it. */
    for (mlsize_t i = 0; i < count; ++i) (void)OP(Field(%{roots}, i));
    void **values = malloc(count * sizeof(void *));
    ox_alias *mapping = pairs ? malloc(pairs * sizeof(ox_alias)) : NULL;
    if (!values || (pairs && !mapping)) {
      free(values); free(mapping);
      caml_raise_out_of_memory();
    }
    for (mlsize_t i = 0; i < count; ++i) values[i] = OP(Field(%{roots}, i));
    copy_aliases(%{aliases}, mapping);
    int status = api->computation_build(values, count, Bool_val(%{tuple:bool value}),
                                        mapping, pairs, &Handle(result)->pointer);
    free(mapping);
    free(values);
    check(status);
    CAMLreturn(result);
  |}
     : computation value)]
;;

let while_loop (condition @ local) (body @ local) (init @ local) =
  [%c.alloc
    ({|
    CAMLreturn(control_flow(Val_unit, %{condition:computation local_value},
                            %{init:op iarray local_value}, %{body:computation local_value},
                            Atom(0)));
  |}
     : op iarray value)]
;;

let conditional predicate (yes @ local) (left @ local) (no @ local) (right @ local) =
  [%c.alloc
    ({|
    CAMLreturn(control_flow(%{predicate:op value}, %{yes:computation local_value},
                            %{left:op iarray local_value}, %{no:computation local_value},
                            %{right:op iarray local_value}));
  |}
     : op iarray value)]
;;

let hlo_text computation =
  [%c.alloc
    ({|
    const char *text;
    check(api->hlo_text(get_handle(%{computation:computation value}, OX_COMPUTATION), &text));
    CAMLreturn(caml_copy_string(text));
  |}
     : string value)]
;;

let compile ~replicated client computation =
  [%c.alloc
    ({|
    CAMLlocal1(result);
    result = allocate_handle(OX_EXECUTABLE, 16 * 1024 * 1024);
    void *c = get_handle(%{client:client value}, OX_CLIENT);
    void *comp = get_handle(%{computation:computation value}, OX_COMPUTATION);
    struct handle *owner = Handle(result);
    int all = Bool_val(%{replicated:bool value});
    BLOCKING_CALL(api->compile(c, comp, all, &owner->pointer));
    CAMLreturn(result);
  |}
     : executable value)]
;;

let execute_slots executable (arguments @ local) (mixed @ local) asynchronous =
  [%c.alloc
    ({|
    CAMLlocal2(result, item);
    void *e = get_handle(%{executable:executable value}, OX_EXECUTABLE);
    int async = Bool_val(%{asynchronous:bool value});
    int devices, inputs, outputs;
    check(api->executable_counts(e, &devices, &inputs, &outputs));
    if (devices <= 0 || inputs > INT_MAX / devices || outputs > INT_MAX / devices)
      caml_invalid_argument("Openxla: invalid executable dimensions");
    read_replicas(%{arguments:buffer iarray iarray local_value},
                  %{mixed:argument list list local_value}, devices, inputs, NULL);
    outputs *= devices;
    result = caml_alloc(outputs, 0);
    for (int i = 0; i < outputs; ++i) Store_field(result, i, Val_unit);
    for (int i = 0; i < outputs; ++i) {
      item = allocate_handle(OX_BUFFER, 0);
      Store_field(result, i, item);
    }
    ox_argument *args = calloc(inputs ? devices * inputs : 1, sizeof(ox_argument));
    void **out = calloc(outputs, sizeof(void *));
    struct handle **owners = calloc(outputs, sizeof(struct handle *));
    if (!args || !out || !owners) {
      free(args); free(out); free(owners);
      caml_raise_out_of_memory();
    }
    read_replicas(%{arguments}, %{mixed}, devices, inputs, args);
    for (int i = 0; i < outputs; ++i) owners[i] = Handle(Field(result, i));
    char error[4096];
    caml_enter_blocking_section();
    int status = api->execute(e, args, devices, inputs, async, out);
    save_error(status, error, sizeof(error));
    for (int i = 0; i < outputs; ++i) owners[i]->pointer = out[i];
    free(args);
    free(out);
    free(owners);
    caml_leave_blocking_section();
    if (status) raise_error(error);
    CAMLreturn(result);
  |}
     : buffer_slot array value)]
;;

let attach ~release_declined slots ~start ~count (mixed @ local) (exclusive @ local) =
  (* PJRT may decline donation. Only a consumed input transfers its accounting block.
     [run_donating] and [run_map] release the input slots after this call. For exclusive
     synchronous donors that PJRT declined, native storage is already gone, so release
     their dependent-memory accounting now. *)
  let donor_count = List.length mixed in
  let donors = Array.create_local ~len:donor_count Null in
  let claimed = Array.create_local ~len:donor_count false in
  [%template List.iteri [@mode local]] mixed ~f:(fun i -> function
    | Borrow _ -> ()
    | Donate b ->
      donors.(i) <- b.handle.memory;
      b.handle.memory <- Null);
  let outputs =
    Array.init count ~f:(fun i ->
      let slot = slots.(start + i) in
      let memory =
        match donated_parameter slot with
        | -1 -> buffer_memory slot
        | p ->
          claimed.(p) <- true;
          Or_null.value_exn donors.(p)
      in
      { handle = { slot; memory = This memory } })
  in
  if release_declined
  then
    for i = 0 to donor_count - 1 do
      if exclusive.(i) && not claimed.(i)
      then (
        let memory = donors.(i) in
        donors.(i) <- Null;
        match memory with
        | This mem -> release_memory mem
        | Null -> ())
    done;
  outputs
;;

let exclusive_donors (mixed @ local) = exclave_
  let flags = Array.create_local ~len:(List.length mixed) false in
  [%template List.iteri [@mode local]] mixed ~f:(fun i -> function
    | Borrow _ -> ()
    | Donate b -> flags.(i) <- buffer_reference_count b = 1);
  flags
;;

let execute ?(asynchronous = false) executable (arguments @ local) (mixed @ local) =
  let exclusive = if asynchronous then [||] else exclusive_donors mixed in
  let slots =
    match mixed with
    | [] -> execute_slots executable (local_ [: arguments :]) [] asynchronous
    | _ :: _ -> execute_slots executable [::] (local_ [ mixed ]) asynchronous
  in
  attach
    ~release_declined:(not asynchronous)
    slots
    ~start:0
    ~count:(Array.length slots)
    mixed
    exclusive [@nontail]
;;

let execute_replicated ~asynchronous executable (arguments @ local) (mixed @ local) =
  let rows = List.length mixed in
  let exclusive = Array.create_local ~len:rows [||] in
  if not asynchronous
  then
    [%template List.iteri [@mode local]] mixed ~f:(fun r row ->
      let flags = Array.create ~len:(List.length row) false in
      [%template List.iteri [@mode local]] row ~f:(fun i -> function
        | Borrow _ -> ()
        | Donate b -> flags.(i) <- buffer_reference_count b = 1);
      exclusive.(r) <- flags);
  let slots = execute_slots executable arguments mixed asynchronous in
  (* The native boundary validates the number of rows and arguments before running.
     Donation metadata refers to parameter numbers within one replica. *)
  match mixed with
  | [] ->
    let rows = Iarray.length arguments in
    let count = Array.length slots / rows in
    Array.init rows ~f:(fun r ->
      attach ~release_declined:false slots ~start:(r * count) ~count [] [||])
  | _ :: _ ->
    let count = Array.length slots / rows in
    let result = Array.create ~len:rows [||] in
    [%template List.iteri [@mode local]] mixed ~f:(fun r row ->
      let flags = if asynchronous then [||] else exclusive.(r) in
      result.(r)
      <- attach
           ~release_declined:(not asynchronous)
           slots
           ~start:(r * count)
           ~count
           row
           flags);
    result
;;
