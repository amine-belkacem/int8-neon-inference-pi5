/*
 * sdot_peak: how many int8 multiply-accumulates per second one core can do
 * with SDOT, measured rather than taken from a datasheet.
 *
 *   sdot_peak <out.json> [iterations]
 *
 * Each SDOT on 128-bit registers does 16 int8 x int8 MACs into four int32.
 * A loop runs N independent accumulator chains (N = 1 ... 24). With one chain
 * every SDOT waits for the previous one, so the rate shows the instruction's
 * latency; with enough chains it shows its throughput, the true ceiling. The
 * engine's kernel uses the by-element form (SDOT ... v.4b[lane]), measured
 * here too. Inline assembly makes each SDOT appear exactly once in the binary
 * whatever the optimiser does. Run it pinned to one core (taskset -c 3).
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>

#include "platform.h"

#if !defined(__aarch64__) || !defined(__ARM_FEATURE_DOTPROD)
#error "sdot_peak needs AArch64 with the dot product extension (e.g. -mcpu=cortex-a76)"
#endif

#include <arm_neon.h>

#define REPEATS 5
#define UNROLL 4

#define L1(X) X(0)
#define L2(X) L1(X) X(1)
#define L4(X) L2(X) X(2) X(3)
#define L8(X) L4(X) X(4) X(5) X(6) X(7)
#define L12(X) L8(X) X(8) X(9) X(10) X(11)
#define L16(X) L12(X) X(12) X(13) X(14) X(15)
#define L24(X) L16(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)

#define DECL(i) int32x4_t r##i = vdupq_n_s32(i);
#define SDOT_VEC(i) __asm__ volatile("sdot %0.4s, %1.16b, %2.16b" : "+w"(r##i) : "w"(va), "w"(vb));
#define SDOT_LANE(i) __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[1]" : "+w"(r##i) : "w"(va), "w"(vb));
#define SUM(i) s = vaddq_s32(s, r##i);

/* Returns elapsed ns; adds the accumulators to *sink so nothing is dead code. */
#define DEF_PEAK(NAME, LIST, OP)                                     \
    static uint64_t NAME(long iters, uint32_t *sink)                  \
    {                                                                 \
        const int8x16_t va = vdupq_n_s8(1);                          \
        const int8x16_t vb = vdupq_n_s8(2);                          \
        LIST(DECL)                                                    \
        const uint64_t t0 = tq_now_ns();                              \
        for (long it = 0; it < iters; ++it) {                         \
            LIST(OP) LIST(OP) LIST(OP) LIST(OP)                       \
        }                                                             \
        const uint64_t t1 = tq_now_ns();                              \
        int32x4_t s = vdupq_n_s32(0);                                 \
        LIST(SUM)                                                     \
        *sink += (uint32_t)vaddvq_s32(s); /* unsigned: wraps, no UB */ \
        return t1 - t0;                                               \
    }

DEF_PEAK(peak_vec_1, L1, SDOT_VEC)
DEF_PEAK(peak_vec_2, L2, SDOT_VEC)
DEF_PEAK(peak_vec_4, L4, SDOT_VEC)
DEF_PEAK(peak_vec_8, L8, SDOT_VEC)
DEF_PEAK(peak_vec_12, L12, SDOT_VEC)
DEF_PEAK(peak_vec_16, L16, SDOT_VEC)
DEF_PEAK(peak_vec_24, L24, SDOT_VEC)
DEF_PEAK(peak_lane_16, L16, SDOT_LANE)

typedef struct {
    const char *form;
    int chains;
    uint64_t (*fn)(long, uint32_t *);
} variant;

static const variant VARIANTS[] = {
    {"vector", 1, peak_vec_1},   {"vector", 2, peak_vec_2},   {"vector", 4, peak_vec_4},
    {"vector", 8, peak_vec_8},   {"vector", 12, peak_vec_12}, {"vector", 16, peak_vec_16},
    {"vector", 24, peak_vec_24}, {"by-element", 16, peak_lane_16},
};

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    long iters = 20000000;
    if (argc < 2 || argc > 3 || (argc == 3 && (iters = strtol(argv[2], NULL, 10)) < 1)) {
        fprintf(stderr, "usage: %s <out.json> [iterations]\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "w");
    if (f == NULL) {
        fprintf(stderr, "%s: cannot open for writing\n", argv[1]);
        return 1;
    }
    uint32_t sink = 0;
    const long freq_before = tq_read_sysfs_long(TQ_SYSFS_FREQ);
    const long temp_before = tq_read_sysfs_long(TQ_SYSFS_TEMP);
    const size_t n_var = sizeof VARIANTS / sizeof VARIANTS[0];

    fprintf(f, "{\n  \"iterations\": %ld,\n  \"unroll\": %d,\n  \"macs_per_sdot\": 16,\n  \"results\": [\n", iters,
            UNROLL);
    for (size_t v = 0; v < n_var; ++v) {
        const variant *var = &VARIANTS[v];
        const double macs = (double)iters * UNROLL * var->chains * 16.0;
        double gmacs[REPEATS];
        var->fn(iters / 10 + 1, &sink); /* warm-up: wakes the clock and the pipeline */
        for (int r = 0; r < REPEATS; ++r) {
            const uint64_t ns = var->fn(iters, &sink);
            gmacs[r] = macs / (double)ns; /* MAC per ns = GMAC/s */
        }
        qsort(gmacs, REPEATS, sizeof gmacs[0], cmp_double);
        printf("%-10s %2d chains: %7.2f GMAC/s (best %.2f)\n", var->form, var->chains, gmacs[REPEATS / 2],
               gmacs[REPEATS - 1]);
        fprintf(f, "    {\"form\": \"%s\", \"chains\": %d, \"gmacs_median\": %.4f, \"gmacs_best\": %.4f}%s\n",
                var->form, var->chains, gmacs[REPEATS / 2], gmacs[REPEATS - 1], v + 1 < n_var ? "," : "");
    }
    fprintf(f, "  ],\n  \"cpu_freq_khz_before\": %ld,\n  \"cpu_freq_khz_after\": %ld,\n", freq_before,
            tq_read_sysfs_long(TQ_SYSFS_FREQ));
    fprintf(f, "  \"temperature_millic_before\": %ld,\n  \"temperature_millic_after\": %ld,\n  \"sink\": %u\n}\n",
            temp_before, tq_read_sysfs_long(TQ_SYSFS_TEMP), (unsigned)sink);
    return fclose(f) == 0 ? 0 : 1;
}
