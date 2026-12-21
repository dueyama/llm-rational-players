/* Diagnostic for this job's private llama-server only. Read the two floats
 * before the caller receives the unmodified llama_get_logits_ith result. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float)==4 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128, "FP32 required");
struct llama_context;
typedef float *(*getter)(struct llama_context *, int32_t);

float *llama_get_logits_ith(struct llama_context *ctx, int32_t idx) {
    getter get = (getter)dlsym(RTLD_NEXT, "llama_get_logits_ith");
    if (!get) abort();
    float *values = get(ctx, idx);
    int saved = errno;
    const char *dest = getenv("GAME_RAW_FD");
    if (values && dest) {
        Dl_info caller = {0}, origin = {0};
        dladdr(__builtin_return_address(0), &caller);
        dladdr((void *)get, &origin);
        uint32_t a, b;
        memcpy(&a, values+32, sizeof(a));
        memcpy(&b, values+33, sizeof(b));
        dprintf(atoi(dest), "%d\t%08x\t%08x\t%s\t%s\n", idx, a, b,
                caller.dli_fname ? caller.dli_fname : "?",
                origin.dli_fname ? origin.dli_fname : "?");
    }
    errno = saved;
    return values;
}
