/* A row is copied bit for bit. This keeps bfloat16 weights and float32 optimizer
   state out of the OCaml heap. The caller owns all five Bigarrays exclusively. */
#include <caml/bigarray.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/threads.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

static struct caml_ba_array *checked(value v, int rank, int kind) {
  struct caml_ba_array *a = Caml_ba_array_val(v);
  if (a->num_dims != rank ||
      (a->flags & (CAML_BA_KIND_MASK | CAML_BA_LAYOUT_MASK)) != kind)
    caml_invalid_argument("Ngram: invalid host row buffer");
  return a;
}

/* Before the first write, allow Linux to use transparent huge pages for the
   table. Only advise pages entirely inside this allocation. Ordinary pages
   work just as well if the system cannot honor the hint. */
CAMLprim value fox_ngram_prefer_huge_pages(value weights) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  struct caml_ba_array *w = checked(weights, 2, CAML_BA_UINT16);
  size_t size = caml_ba_byte_size(w);
  long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) return Val_unit;
  size_t skip = (page - (uintptr_t)w->data % page) % page;
  if (size > skip) {
    size_t span = (size - skip) / page * page;
    if (span) (void)madvise((char *)w->data + skip, span, MADV_HUGEPAGE);
  }
#else
  (void)weights;
#endif
  return Val_unit;
}

static value transfer(value ids, value weights, value state, value batch_weights,
                      value batch_state, int write) {
  CAMLparam5(ids, weights, state, batch_weights, batch_state);
  struct caml_ba_array *i = checked(ids, 1, CAML_BA_INT64);
  struct caml_ba_array *w = checked(weights, 2, CAML_BA_UINT16);
  struct caml_ba_array *s = checked(state, 2, CAML_BA_FLOAT32);
  struct caml_ba_array *b = checked(batch_weights, 2, CAML_BA_UINT16);
  struct caml_ba_array *m = checked(batch_state, 2, CAML_BA_FLOAT32);
  if (s->dim[0] != w->dim[0] || b->dim[0] != i->dim[0] ||
      m->dim[0] != i->dim[0] || w->dim[1] != b->dim[1] || w->dim[1] <= 0 ||
      s->dim[1] != 2 || m->dim[1] != 2)
    caml_invalid_argument("Ngram: inconsistent host row dimensions");
  const int64_t *indices = i->data;
  const size_t n = i->dim[0], rows = w->dim[0], bytes = w->dim[1] * sizeof(uint16_t);
  char *table = w->data, *batch = b->data;
  float *stats = s->data, *batch_stats = m->data;
  /* Check the whole layout before committing either array. The layout comes from
     the private, immutable dictionary and never escapes the table. */
  for (size_t j = 0; j < n; j++) {
    if ((uint64_t)indices[j] >= rows)
      caml_invalid_argument("Ngram: row outside the host table");
  }
  caml_enter_blocking_section();
  for (size_t j = 0; j < n; j++) {
    size_t row = indices[j];
    if (write) {
      memcpy(table + row * bytes, batch + j * bytes, bytes);
      memcpy(stats + row * 2, batch_stats + j * 2, 2 * sizeof(float));
    } else {
      memcpy(batch + j * bytes, table + row * bytes, bytes);
      memcpy(batch_stats + j * 2, stats + row * 2, 2 * sizeof(float));
    }
  }
  caml_leave_blocking_section();
  CAMLreturn(Val_unit);
}

CAMLprim value fox_ngram_rows_read(value ids, value w, value s, value b, value m) {
  return transfer(ids, w, s, b, m, 0);
}

CAMLprim value fox_ngram_rows_write(value ids, value w, value s, value b, value m) {
  return transfer(ids, w, s, b, m, 1);
}
