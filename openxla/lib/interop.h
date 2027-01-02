#pragma once

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <caml/address_class.h>
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>
#include "openxla.h"

static const ox_api *api;
static char loaded_path[PATH_MAX];
static pthread_mutex_t loader_mutex = PTHREAD_MUTEX_INITIALIZER;

static void raise_error(const char *message) {
  const value *exception = caml_named_value("ocaml_openxla.error");
  if (exception) caml_raise_with_string(*exception, message);
  caml_failwith(message);
}

/* Never unload XLA: it may have process-wide threads and registrations. */
static int try_library(const char *path, char *error, size_t error_size) {
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    snprintf(error, error_size, "%s", dlerror());
    return 0;
  }
  dlerror();
  const ox_api *(*get_api)(int) = (const ox_api *(*)(int))dlsym(library, "ocaml_openxla_get_api");
  const char *problem = dlerror();
  if (problem) {
    snprintf(error, error_size, "%s", problem);
    return -1;
  }
  const ox_api *loaded = get_api(OX_ABI_VERSION);
  if (!loaded || loaded->size != sizeof(ox_api)) {
    snprintf(error, error_size,
             "OpenXLA backend ABI mismatch: expected ABI %d. "
             "Rebuild the adapter and bindings from the same revision. Library: %s",
             OX_ABI_VERSION, path);
    return -1;
  }
  api = loaded;
  if (!realpath(path, loaded_path)) snprintf(loaded_path, sizeof(loaded_path), "%s", path);
  return 1;
}

static int try_directory(const char *dir, const char *suffix, char *error, size_t size) {
  char path[PATH_MAX];
  if (snprintf(path, sizeof(path), "%s/%s", dir, suffix) >= (int)sizeof(path)) return 0;
  return try_library(path, error, size);
}

static int locate_backend(char *error, size_t size) {
  const char *explicit_path = getenv("OPENXLA_LIBRARY");
  if (explicit_path && *explicit_path) return try_library(explicit_path, error, size);
  int found = try_library("libopenxla.so", error, size);
  if (found) return found;

  /* Bytecode: beside dllopenxla_stubs.so. Native: beside the executable or
     in its sibling lib/stublibs directory. The native/ path is for dune exec. */
  Dl_info info;
  if (dladdr((void *)&locate_backend, &info) && info.dli_fname) {
    char dir[PATH_MAX];
    if (realpath(info.dli_fname, dir)) {
      char *slash = strrchr(dir, '/');
      if (slash) {
        *slash = '\0';
        const char *suffixes[] = {"libopenxla.so", "../native/libopenxla.so", "../lib/stublibs/libopenxla.so"};
        for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
          found = try_directory(dir, suffixes[i], error, size);
          if (found) return found;
        }
      }
    }
  }
  const char *switch_prefix = getenv("OPAM_SWITCH_PREFIX");
  if (switch_prefix && *switch_prefix) {
    found = try_directory(switch_prefix, "lib/stublibs/libopenxla.so", error, size);
    if (found) return found;
  }
  const char *search = getenv("CAML_LD_LIBRARY_PATH");
  if (search && *search) {
    char *copy = strdup(search);
    if (!copy) { snprintf(error, size, "Out of memory locating OpenXLA"); return -1; }
    char *state;
    for (char *dir = strtok_r(copy, ":", &state); dir; dir = strtok_r(NULL, ":", &state)) {
      found = try_directory(dir, "libopenxla.so", error, size);
      if (found) { free(copy); return found; }
    }
    free(copy);
  }
  snprintf(error, size, "Cannot find libopenxla.so; build/install the native backend, set OPENXLA_LIBRARY, or call Openxla.Backend.load");
  return 0;
}

static void ensure_backend(const char *requested) {
  char error[2048] = {0};
  int ok = 1;
  pthread_mutex_lock(&loader_mutex);
  if (api) {
    if (requested) {
      char canonical[PATH_MAX];
      const char *name = realpath(requested, canonical) ? canonical : requested;
      if (strcmp(name, loaded_path) != 0) {
        snprintf(error, sizeof(error), "An OpenXLA backend is already loaded; it cannot be replaced");
        ok = 0;
      }
    }
  } else {
    ok = (requested ? try_library(requested, error, sizeof(error)) : locate_backend(error, sizeof(error))) == 1;
  }
  pthread_mutex_unlock(&loader_mutex);
  if (!ok) raise_error(error);
}

struct handle { void *pointer; int kind; };
#define Handle(v) (*(struct handle **)Data_custom_val(v))

static void finalize(value v) {
  struct handle *h = Handle(v);
  if (h) {
    if (h->pointer) api->destroy(h->kind, h->pointer);
    free(h);
  }
}
static struct custom_operations handle_ops = {
  "ocaml_openxla.handle.v1", finalize, custom_compare_default,
  custom_hash_default, custom_serialize_default, custom_deserialize_default,
  custom_compare_ext_default, custom_fixed_length_default
};
static value allocate_handle(int kind, size_t memory) {
  CAMLparam0();
  CAMLlocal1(v);
  v = caml_alloc_custom_mem(&handle_ops, sizeof(struct handle *), memory);
  Handle(v) = NULL;
  struct handle *h = calloc(1, sizeof(struct handle));
  if (!h) caml_raise_out_of_memory();
  h->kind = kind;
  Handle(v) = h;
  CAMLreturn(v);
}
static void *get_handle(value v, int kind) {
  if (Custom_ops_val(v) != &handle_ops || !Handle(v) || Handle(v)->kind != kind || !Handle(v)->pointer)
    caml_invalid_argument("Openxla: invalid native handle");
  return Handle(v)->pointer;
}
/* Each backing buffer has one dependent-memory block, shared across retained
   slots and transferred on successful donation. The GC sees the same block
   at allocation and finalization, even if an alias outlives the first slot.

   Keep the block in the minor heap and cap each buffer's accounted size to the
   current domain's minor heap size (one quarter of the default minor dependent
   limit). [caml_alloc_custom_dep] places blocks above [custom_minor_max_size]
   directly on the major heap, where [caml_free_dependent_memory] does not undo
   major slice pacing, and a single charge above the minor dependent limit would
   request a minor GC before [Buffer.release] can run. Keeping the block young
   lets explicit release reclaim its accounting immediately without GC work,
   while unreleased buffers still trigger collections promptly. */
static void free_buffer_memory(value v) {
  /* [caml_free_dependent_memory] updates the current domain's minor dependent
     counter whenever [Is_young(v)] holds. Only reclaim a young block on the
     domain that owns its minor heap; otherwise leave it for that domain's
     minor GC finalizer. */
  if (Is_young(v) &&
      ((const value *)v < Caml_state->young_start ||
       (const value *)v >= Caml_state->young_end))
    return;
  size_t bytes = atomic_exchange((_Atomic size_t *)Data_custom_val(v), 0);
  if (bytes) caml_free_dependent_memory(v, bytes);
}
static void finalize_buffer_memory(value v) {
  free_buffer_memory(v);
}
static struct custom_operations buffer_memory_ops = {
  "ocaml_openxla.buffer_memory.v1", finalize_buffer_memory, custom_compare_default,
  custom_hash_default, custom_serialize_default, custom_deserialize_default,
  custom_compare_ext_default, custom_fixed_length_default
};
static value allocate_buffer_memory(size_t bytes) {
  CAMLparam0();
  CAMLlocal1(memory);
  memory = caml_alloc_custom(&buffer_memory_ops, sizeof(_Atomic size_t), 0, 1);
  size_t minor_bytes =
    (size_t)((const char *)Caml_state->young_end - (const char *)Caml_state->young_start);
  size_t accounted = minor_bytes && bytes > minor_bytes ? minor_bytes : bytes;
  atomic_init((_Atomic size_t *)Data_custom_val(memory), accounted);
  if (accounted) caml_alloc_dependent_memory(memory, accounted);
  CAMLreturn(memory);
}

/* Raw.buffer is unboxed. The first field of Raw.buffer_handle is the slot. */
static void *get_buffer(value buffer) {
  return get_handle(Field(buffer, 0), OX_BUFFER);
}
/* Exactly one source is populated. Validate immutable arguments before
   allocating, then copy only stable pointers and flags into the call. */
static void read_arguments(value array, value mixed, int count, ox_argument *out) {
  if (Is_block(mixed)) {
    int i = 0;
    for (; Is_block(mixed); mixed = Field(mixed, 1), ++i) {
      if (i >= count) caml_invalid_argument("Openxla: too many executable arguments");
      value argument = Field(mixed, 0);
      void *buffer = get_buffer(Field(argument, 0));
      /* Raw.argument has two block constructors, Borrow (0) and Donate (1). */
      if (out) out[i] = (ox_argument){buffer, Tag_val(argument) == 1};
    }
    if (i != count) caml_invalid_argument("Openxla: too few executable arguments");
  } else {
    if (Wosize_val(array) != (mlsize_t)count)
      caml_invalid_argument("Openxla: incorrect number of executable arguments");
    for (int i = 0; i < count; ++i) {
      void *buffer = get_buffer(Field(array, i));
      if (out) out[i] = (ox_argument){buffer, 0};
    }
  }
}
static void read_replicas(value rows, value mixed, int devices, int inputs, ox_argument *out) {
  if (Is_block(mixed)) {
    for (int r = 0; r < devices; ++r) {
      if (!Is_block(mixed)) caml_invalid_argument("Openxla: too few local replicas");
      read_arguments(Atom(0), Field(mixed, 0), inputs, out ? out + r * inputs : NULL);
      mixed = Field(mixed, 1);
    }
    if (Is_block(mixed)) caml_invalid_argument("Openxla: too many local replicas");
  } else {
    if (Wosize_val(rows) != (mlsize_t)devices)
      caml_invalid_argument("Openxla: incorrect number of local replicas");
    for (int r = 0; r < devices; ++r)
      read_arguments(Field(rows, r), Val_emptylist, inputs, out ? out + r * inputs : NULL);
  }
}
static void check(int status) { if (status) raise_error(api->error()); }
/* Preserve errors before reacquiring the runtime, which can run signal handlers.
   Native results are attached to stable C-heap owners before that point too:
   an asynchronous OCaml exception must not orphan a newly created resource. */
static void save_error(int status, char *error, size_t size) {
  if (status) snprintf(error, size, "%s", api->error());
}
/* The client may release the runtime lock while initializing CUDA. */
static int64_t *gpu_ordinals(value array, int *count) {
  mlsize_t n = Wosize_val(array);
  if (!n || n > INT_MAX) caml_invalid_argument("Openxla: expected at least one GPU");
  intnat previous = -1;
  for (mlsize_t i = 0; i < n; ++i) {
    intnat device = Long_val(Field(array, i));
    if (device < 0 || device > INT_MAX) caml_invalid_argument("Openxla: invalid GPU ordinal");
    if (device <= previous) caml_invalid_argument("Openxla: GPU ordinals must be increasing");
    previous = device;
  }
  int64_t *devices = calloc(n, sizeof(int64_t));
  if (!devices) caml_raise_out_of_memory();
  for (mlsize_t i = 0; i < n; ++i) devices[i] = Long_val(Field(array, i));
  *count = (int)n;
  return devices;
}
static int dimensions(value array, int64_t *dims) {
  mlsize_t count = Wosize_val(array);
  if (count > OX_MAX_RANK) caml_invalid_argument("Openxla: maximum rank is 16");
  for (mlsize_t i = 0; i < count; ++i) dims[i] = Long_val(Field(array, i));
  return (int)count;
}
static int element_type(int kind) {
  switch (kind) {
    case CAML_BA_FLOAT32: return OX_F32;
    case CAML_BA_FLOAT64: return OX_F64;
    case CAML_BA_INT32: return OX_S32;
    case CAML_BA_INT64: return OX_S64;
    case CAML_BA_CHAR: return OX_PRED;
    case CAML_BA_SINT8: return OX_S8;
    case CAML_BA_UINT8: return OX_U8;
    case CAML_BA_SINT16: return OX_S16;
    case CAML_BA_UINT16: return OX_U16;
    case CAML_BA_FLOAT16: return OX_F16;
    default: caml_invalid_argument("Openxla: unsupported Bigarray kind");
  }
}
static void bigarray_shape(value array, int bf16_bits, ox_shape *shape) {
  struct caml_ba_array *ba = Caml_ba_array_val(array);
  if ((ba->flags & CAML_BA_LAYOUT_MASK) != CAML_BA_C_LAYOUT)
    caml_invalid_argument("Openxla: expected a C-layout Bigarray");
  shape->dtype = element_type(ba->flags & CAML_BA_KIND_MASK);
  if (bf16_bits) {
    if (shape->dtype != OX_U16) caml_invalid_argument("Openxla: expected uint16 bfloat16 bits");
    shape->dtype = OX_BF16;
  }
  if (ba->num_dims > OX_MAX_RANK) caml_invalid_argument("Openxla: maximum rank is 16");
  shape->rank = ba->num_dims;
  for (int i = 0; i < shape->rank; ++i) shape->dims[i] = ba->dim[i];
}
static size_t input_shape(value array, value bf16_bits, ox_shape *shape) {
  bigarray_shape(array, Bool_val(bf16_bits), shape);
  size_t bytes = caml_ba_byte_size(Caml_ba_array_val(array));
  if (shape->dtype == OX_PRED) {
    const uint8_t *data = Caml_ba_data_val(array);
    for (size_t i = 0; i < bytes; ++i)
      if (data[i] > 1) caml_invalid_argument("Openxla: predicates must be bytes 0 or 1");
  }
  return bytes;
}
static size_t shape_bytes(const ox_shape *shape) {
  size_t size = ox_width(shape->dtype);
  if (!size) caml_invalid_argument("Openxla: unsupported element type");
  for (int i = 0; i < shape->rank; ++i) {
    if (shape->dims[i] < 0 || (shape->dims[i] && size > SIZE_MAX / (uint64_t)shape->dims[i]))
      caml_invalid_argument("Openxla: tensor byte size overflows");
    size *= (size_t)shape->dims[i];
  }
  return size;
}
static value export_shape(const ox_shape *shape) {
  CAMLparam0();
  CAMLlocal2(result, dims);
  dims = caml_alloc(shape->rank, 0);
  for (int i = 0; i < shape->rank; ++i) {
    if (shape->dims[i] > Max_long) caml_failwith("Openxla: dimension exceeds OCaml integer range");
    Store_field(dims, i, Val_long(shape->dims[i]));
  }
  result = caml_alloc_tuple(2);
  Store_field(result, 0, Val_int(shape->dtype));
  Store_field(result, 1, dims);
  CAMLreturn(result);
}

static void resolve_plugin(value path, char plugin[PATH_MAX]) {
  /* The plugin normally lives beside libopenxla.so. Copy the path out of
     the OCaml heap before releasing the runtime lock. */
  if (caml_string_length(path) >= PATH_MAX ||
      strlen(String_val(path)) != caml_string_length(path))
    caml_invalid_argument("Openxla: invalid GPU plugin path");
  strcpy(plugin, String_val(path));
  if (!plugin[0]) {
    const char *name = "pjrt_c_api_gpu_plugin.so";
    Dl_info info;
    if (dladdr((void *)api->client_create, &info) && info.dli_fname &&
        realpath(info.dli_fname, plugin)) {
      char *base = strrchr(plugin, '/');
      if (base && (size_t)(base - plugin + 1) + strlen(name) < PATH_MAX)
        strcpy(base + 1, name);
      else plugin[0] = 0;
    } else plugin[0] = 0;
    if (!plugin[0] || access(plugin, R_OK) != 0) strcpy(plugin, name);
  }
  char canonical[PATH_MAX];
  if (strchr(plugin, '/') && realpath(plugin, canonical)) strcpy(plugin, canonical);
}
