#ifndef OCAML_OPENXLA_H
#define OCAML_OPENXLA_H

#include <stddef.h>
#include <stdint.h>

/* Private, versioned C boundary. C++ objects never cross into OCaml. */
#define OX_ABI_VERSION 32
#define OX_MAX_RANK 16
enum ox_kind { OX_CLIENT, OX_BUILDER, OX_OP, OX_COMPUTATION, OX_BUFFER, OX_EXECUTABLE };
enum ox_reduction {
  OX_REDUCE_SUM, OX_REDUCE_PROD, OX_REDUCE_MIN, OX_REDUCE_MAX,
  OX_REDUCE_ALL, OX_REDUCE_ANY, OX_REDUCE_MEAN
};
enum ox_dtype {
  OX_F32, OX_F64, OX_S32, OX_S64, OX_PRED, OX_S8, OX_U8, OX_S16, OX_U16,
  OX_F16, OX_BF16
};
static inline int ox_width(int dtype) {
  switch (dtype) {
    case OX_PRED: case OX_S8: case OX_U8: return 1;
    case OX_F16: case OX_BF16: case OX_S16: case OX_U16: return 2;
    case OX_F32: case OX_S32: return 4;
    case OX_F64: case OX_S64: return 8;
    default: return 0;
  }
}
enum ox_precision { OX_DEFAULT, OX_HIGH, OX_HIGHEST };
enum ox_dot_mode { OX_DOT_PLAIN, OX_DOT_BATCHED, OX_DOT_SHARED_RHS };
enum ox_ragged_dot { OX_GROUPED_MATMUL, OX_GROUPED_MATMUL_TRANSPOSED, OX_GROUPED_OUTER_SUM };
enum ox_binary {
  OX_ADD, OX_SUB, OX_MUL, OX_DIV, OX_MIN, OX_MAX,
  OX_EQ, OX_NE, OX_LT, OX_LE, OX_GT, OX_GE, OX_AND, OX_OR, OX_XOR, OX_POW
};
enum ox_collective {
  OX_ALL_REDUCE_SUM, OX_ALL_GATHER, OX_REDUCE_SCATTER_SUM, OX_REPLICA_RANK, OX_ALL_TO_ALL
};
enum ox_unary {
  OX_NEG, OX_EXP, OX_LOG, OX_TANH, OX_SQRT, OX_ABS,
  OX_SIN, OX_COS, OX_NOT, OX_EXPM1, OX_LOG1P, OX_RSQRT, OX_ERF,
  OX_ZEROS_LIKE, OX_ONES_LIKE, OX_OPTIMIZATION_BARRIER,
  OX_ROUND_F4E2M1FN, OX_ROUND_F8E4M3FN, OX_ROUND_F8E5M2, OX_DECODE_F8E4M3FN
};

typedef struct {
  int dtype;
  int rank;
  int64_t dims[OX_MAX_RANK];
} ox_shape;

/* [members] is a row-major array of [replicas] global IDs. NULL denotes one
   group in replica order. Only a global sum may leave [replicas] unspecified (0). */
typedef struct {
  int replicas, group_size;
  const int64_t *members;
} ox_replica_groups;
typedef struct { int64_t parameter, output; } ox_alias;
typedef struct { void *buffer; int donate; } ox_argument;

typedef struct { void *computation; void *const *operands; int count; } ox_branch;

typedef struct {
  const char *coordinator_address;
  int process_id, num_processes, timeout_seconds;
} ox_distributed;

/* Fallible calls return 0 on success, otherwise error() describes the failure.
   Error strings belong to the calling thread and last until its next call. */
typedef struct {
  size_t size;
  const char *(*error)(void);
  void (*destroy)(int kind, void *handle);
  int (*client_create)(int count, void **out);
  int (*gpu_create)(const char *plugin, const int64_t *devices, int count,
                    float fraction, int preallocate, const ox_distributed *distributed,
                    void **out);
  int (*plugin_create)(const char *name, const char *plugin, void **out);
  int (*client_shutdown)(void *client);
  int (*client_info)(void *client, char *platform, char *device, size_t size);
  int (*client_cuda_capability)(void *client, char *out, size_t size);
  int (*client_device_count)(void *client, int local, int *out);
  int (*client_process_index)(void *client, int *out);
  int (*client_bytes_in_use)(void *client, int64_t *out);
  int (*buffer_create)(void *client, int device, const ox_shape *shape,
                       const void *data, size_t bytes, void **out);
  int (*buffer_retain)(void *buffer, void **out);
  void (*buffer_release)(void *buffer);
  int64_t (*buffer_reference_count)(void *buffer);
  int (*buffer_donated_parameter)(void *buffer, int *parameter);
  int (*buffer_device)(void *buffer, int *device);
  int (*buffer_shape)(void *buffer, ox_shape *out);
  int (*buffer_await_ready)(void *buffer);
  int (*buffer_copy)(void *buffer, void *data, size_t bytes);
  int (*builder_create)(const char *name, void **out);
  int (*parameter)(void *builder, int64_t index, const ox_shape *shape,
                   const char *name, void **out);
  int (*constant)(void *builder, const ox_shape *shape, const void *data,
                  size_t bytes, void **out);
  int (*binary)(int operation, void *lhs, void *rhs, void **out);
  int (*dot)(int precision, int mode, int f32_output, void *lhs, void *rhs, void **out);
  int (*unary)(int operation, void *operand, void **out);
  int (*optimization_barrier_many)(void *const *operands, int count, void **outputs);
  int (*select)(void *mask, void *when_true, void *when_false, void **out);
  int (*slice)(void *operand, int rank, const int64_t *starts, const int64_t *limits,
               const int64_t *strides, void **out);
  int (*replica_id)(void *builder, void **out);
  int (*collective)(int operation, void *operand, int axis, int concat_axis,
                    const ox_replica_groups *groups, void **out);
  int (*collective_permute)(void *operand, const int64_t *targets, int replicas, void **out);
  int (*iota)(void *builder, const ox_shape *shape, int axis, void **out);
  int (*argsort)(void *operand, int axis, int descending, void **out);
  int (*gather)(void *operand, int axis, void *indices, void **out);
  int (*index_add)(void *operand, int axis, void *indices, void *updates, void **out);
  int (*concatenate)(void *const *operands, int count, int axis, void **out);
  int (*reshape)(void *operand, int rank, const int64_t *dims, void **out);
  int (*transpose)(void *operand, int rank, const int64_t *permutation, void **out);
  int (*broadcast)(void *operand, int rank, const int64_t *dims,
                   int axes_count, const int64_t *axes, void **out);
  int (*reduce)(int operation, void *operand, int count, const int64_t *axes, void **out);
  int (*convert)(void *operand, int dtype, void **out);
  int (*bitcast)(void *operand, int dtype, void **out);
  int (*op_shape)(void *operand, ox_shape *out);
  int (*computation_build)(void *const *roots, int count, int tuple,
                           const ox_alias *aliases, int alias_count, void **out);
  int (*hlo_text)(void *computation, const char **out);
  int (*compile)(void *client, void *computation, int replicated, void **out);
  int (*executable_counts)(void *executable, int *devices, int *inputs, int *outputs);
  int (*executable_output_shape)(void *executable, int index, ox_shape *out);
  /* Arguments and outputs are flat, in local-device-major order. */
  int (*execute)(void *executable, const ox_argument *arguments, int devices,
                 int count, int asynchronous, void **outputs);
  int (*while_loop)(void *condition, const ox_branch *body, void **outputs);
  int (*tuple_size)(void *computation, int *out);
  int (*conditional)(void *predicate, const ox_branch *on_true, const ox_branch *on_false,
                     int count, void **outputs);
  int (*dynamic_update_slice)(void *operand, void *update, void *const *starts,
                              int count, void **out);
  int (*cudnn_attention)(int64_t window, double rate, int backward, void *const *operands,
                         int count, void **outputs);
  int (*triton_call)(const char *config, void *const *operands, int count,
                     const ox_shape *results, int result_count,
                     const ox_alias *aliases, int alias_count, void **out);
  int (*nvfp4_dot)(void *lhs, void *rhs, void *lhs_scales, void *rhs_scales,
                   void *scale, void **out);
  int (*ragged_dot)(int mode, void *sizes, void *lhs, void *rhs, void **out);
  int (*packed_nvfp4_dot)(void *lhs, void *rhs, void *lhs_scales, void *rhs_scales,
                          void *scale, void **out);
  int (*separate_attention)(int64_t window, int64_t slots_per_row,
                            void *const *operands, int count, void **out);
} ox_api;

#ifdef __cplusplus
extern "C" {
#endif
const ox_api *ocaml_openxla_get_api(int version);
#ifdef __cplusplus
}
#endif
#endif
