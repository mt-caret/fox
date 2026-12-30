/* Linux CUDA_INJECTION64_PATH collector, CUPTI 13.0.
   Write six-column kernel and optional memory copy records. */
#include <cupti.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static FILE *trace;
static int first_gpu_only;

static void check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;
    const char *message = "unknown error";
    cuptiGetResultString(result, &message);
    fprintf(stderr, "CUPTI error %d: %s\n", result, message);
    abort();
}

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *records) {
    *records = 0;
    *size = 4 << 20;
    *buffer = malloc(*size);
    if (!*buffer) abort();
}

static void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                              size_t capacity, size_t used) {
    (void)capacity;
    CUpti_Activity *record = NULL;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, used, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const CUpti_ActivityMemcpy6 *copy = (const void *)record;
            if (first_gpu_only && copy->deviceId != 0) continue;
            fprintf(trace, "%" PRIu64 "\t%" PRIu64 "\t%u\tM\t%" PRIu64 "\t%u\n",
                    copy->start, copy->end, copy->streamId, copy->bytes,
                    (unsigned)copy->copyKind);
            continue;
        }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const CUpti_ActivityKernel10 *kernel = (const void *)record;
        if (first_gpu_only && kernel->deviceId != 0) continue;
        fprintf(trace, "%" PRIu64 "\t%" PRIu64 "\t%u\tK\t0\t%s\n",
                kernel->start, kernel->end, kernel->streamId, kernel->name);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) check(status);
    size_t dropped;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    if (dropped || fflush(trace) || ferror(trace)) {
        fprintf(stderr, "Incomplete kernel trace (%zu dropped records)\n", dropped);
        abort();
    }
    free(buffer);
}

static void flush(void) {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
}

int InitializeInjection(void) {
    const char *path = getenv("TRACE_OUT");
    first_gpu_only = getenv("TRACE_FIRST_GPU_ONLY") != NULL;
    if (!path || !(trace = fopen(path, "wx"))) {
        fprintf(stderr, "Set TRACE_OUT to a new, writable file\n");
        abort();
    }
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    if (getenv("TRACE_COPIES")) check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    check(cuptiActivityFlushPeriod(50));
    if (atexit(flush)) abort();
    return 1;
}
