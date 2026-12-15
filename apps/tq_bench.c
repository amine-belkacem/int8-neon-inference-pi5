/*
 * tq_bench: latency of the engine on real tiles, measured from C.
 *
 *   tq_bench <model.tq> <tiles.bin> <out.json> <warmup> <runs> [n_tiles] [threads]
 *
 * Batch 1, `threads` threads (default 1: no pool). The first n_tiles tiles (default 64) of tiles.bin are
 * cycled through: `warmup` untimed inferences, then `runs` timed ones, each
 * timed alone with a monotonic clock. Only n_tiles tiles are loaded, so the
 * peak RSS reported is the engine's (binary, model, arena, a few tiles) and
 * not the 50 MB test set. The CPU temperature and clock are sampled every
 * SAMPLE_EVERY runs; scripts/bench_pi.py decides whether the run is valid.
 *
 * After the timed runs, min(runs, PROFILE_RUNS) more inferences go through the op hook,
 * which stamps the clock after each op: the median time of each op gives the
 * per-layer throughput (requirement E7). These runs are not in latencies_ms.
 */

/* clock_gettime is POSIX, not ISO C11: ask for it explicitly. */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "tq/build_info.h"
#include "tq/tinyq.h"

#ifndef TQ_BUILD_FLAGS
#define TQ_BUILD_FLAGS "unknown"
#endif

#define SAMPLE_EVERY 25
#define DEFAULT_TILES 64
#define MAX_CLASSES 64
#define PROFILE_RUNS 200

typedef struct {
    uint64_t stamp[TQ_MAX_OPS];
} op_clock;

static void stamp_op(void *ctx, int op_index, const int8_t *out, size_t n_bytes)
{
    (void)out;
    (void)n_bytes;
    ((op_clock *)ctx)->stamp[op_index] = tq_now_ns();
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median time of each op over `n` profiled runs (op_ms: n_ops values, work: n x n_ops). */
static void profile_ops(const tq_engine *engine, const uint8_t *tiles, size_t tile_bytes, long n_tiles, long n,
                        double *work, double *op_ms)
{
    const int n_ops = engine->model->n_ops;
    int8_t logits[MAX_CLASSES];
    op_clock clk;
    for (long r = 0; r < n; ++r) {
        const uint64_t t0 = tq_now_ns();
        tq_run(engine, tiles + (size_t)(r % n_tiles) * tile_bytes, logits, NULL, stamp_op, &clk);
        for (int i = 0; i < n_ops; ++i) {
            const uint64_t prev = i == 0 ? t0 : clk.stamp[i - 1];
            work[(size_t)i * (size_t)n + (size_t)r] = (double)(clk.stamp[i] - prev) / 1e6;
        }
    }
    for (int i = 0; i < n_ops; ++i) {
        double *col = work + (size_t)i * (size_t)n;
        qsort(col, (size_t)n, sizeof *col, cmp_double);
        op_ms[i] = col[n / 2];
    }
}

static int parse_count(const char *s, long min, long max, long *out)
{
    char *end = NULL;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < min || v > max) {
        return 0;
    }
    *out = v;
    return 1;
}

static uint8_t *read_tiles(const char *path, size_t tile_bytes, size_t n_tiles)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    uint8_t *buf = (uint8_t *)tq_alloc_aligned(tile_bytes * n_tiles);
    if (buf != NULL && fread(buf, 1, tile_bytes * n_tiles, f) != tile_bytes * n_tiles) {
        tq_free_aligned(buf);
        buf = NULL;
    }
    fclose(f);
    return buf;
}

/* At most PROFILE_RUNS, and never more than the timed runs (keeps smoke tests under QEMU short). */
static long profile_runs(long runs)
{
    return runs < PROFILE_RUNS ? runs : PROFILE_RUNS;
}

static int write_json(const char *path, const tq_model *model, size_t arena, long warmup, long runs,
                      long n_tiles, const double *lat_ms, const long *temp, const long *freq, long n_samples,
                      long rss_loaded_kb, long rss_peak_kb, const double *op_ms, long threads)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        return 0;
    }
    fprintf(f, "{\n  \"engine\": \"tinyq\",\n  \"build_target\": \"%s\",\n  \"build_flags\": \"%s\",\n",
            tq_build_target(), TQ_BUILD_FLAGS);
    fprintf(f, "  \"kernels\": \"%s\",\n  \"profile_runs\": %ld,\n  \"op_types\": [", tq_kernels_name(),
            profile_runs(runs));
    for (int i = 0; i < model->n_ops; ++i) {
        fprintf(f, "%s\"%s\"", i ? ", " : "", tq_op_type_name(model->ops[i].type));
    }
    fprintf(f, "],\n  \"op_ms_median\": [");
    for (int i = 0; i < model->n_ops; ++i) {
        fprintf(f, "%s%.6f", i ? ", " : "", op_ms[i]);
    }
    fprintf(f, "],\n");
    fprintf(f, "  \"threads\": %ld,\n  \"n_ops\": %u,\n  \"arena_bytes\": %zu,\n", threads, model->n_ops, arena);
    fprintf(f, "  \"warmup_runs\": %ld,\n  \"runs\": %ld,\n  \"distinct_tiles\": %ld,\n", warmup, runs, n_tiles);
    fprintf(f, "  \"rss_after_load_kb\": %ld,\n  \"rss_peak_kb\": %ld,\n", rss_loaded_kb, rss_peak_kb);
    fprintf(f, "  \"temperature_millic\": [");
    for (long i = 0; i < n_samples; ++i) {
        fprintf(f, "%s%ld", i ? ", " : "", temp[i]);
    }
    fprintf(f, "],\n  \"cpu_freq_khz\": [");
    for (long i = 0; i < n_samples; ++i) {
        fprintf(f, "%s%ld", i ? ", " : "", freq[i]);
    }
    fprintf(f, "],\n  \"latencies_ms\": [");
    for (long i = 0; i < runs; ++i) {
        fprintf(f, "%s%.6f", i ? ", " : "", lat_ms[i]);
    }
    fprintf(f, "]\n}\n");
    return fclose(f) == 0;
}

int main(int argc, char **argv)
{
    long warmup = 0, runs = 0, n_tiles = DEFAULT_TILES, threads = 1;
    if (argc < 6 || argc > 8 || !parse_count(argv[4], 0, 1000000, &warmup)
        || !parse_count(argv[5], 2, 1000000, &runs) || (argc >= 7 && !parse_count(argv[6], 1, 100000, &n_tiles))
        || (argc == 8 && !parse_count(argv[7], 1, TQ_MAX_THREADS, &threads))) {
        fprintf(stderr, "usage: %s <model.tq> <tiles.bin> <out.json> <warmup> <runs> [n_tiles] [threads 1-%d]\n",
                argv[0], TQ_MAX_THREADS);
        return 2;
    }

    uint8_t *blob = NULL;
    size_t blob_size = 0;
    static tq_model model;
    tq_engine engine;
    tq_status st;
    if ((st = tq_read_file(argv[1], &blob, &blob_size)) != TQ_OK
        || (st = tq_model_parse(blob, blob_size, &model)) != TQ_OK) {
        fprintf(stderr, "%s: %s\n", argv[1], tq_status_str(st));
        return 1;
    }
    if (model.n_classes > MAX_CLASSES) {
        fprintf(stderr, "too many classes\n");
        return 1;
    }
    const size_t tile_bytes = (size_t)model.in_h * model.in_w * model.in_c;
    uint8_t *tiles = read_tiles(argv[2], tile_bytes, (size_t)n_tiles);
    const size_t arena_size = tq_arena_bytes(&model);
    void *arena = tq_alloc_aligned(arena_size);
    const long n_samples = runs / SAMPLE_EVERY + 2;
    double *lat_ms = (double *)malloc(sizeof(double) * (size_t)runs);
    long *temp = (long *)malloc(sizeof(long) * (size_t)n_samples);
    long *freq = (long *)malloc(sizeof(long) * (size_t)n_samples);
    if (tiles == NULL || arena == NULL || lat_ms == NULL || temp == NULL || freq == NULL
        || tq_engine_init(&engine, &model, arena, arena_size) != TQ_OK) {
        fprintf(stderr, "setup failed (tiles file too short or out of memory)\n");
        return 1;
    }
    tq_pool *pool = NULL;
    if (threads > 1) {
        if (tq_pool_create((int)threads, &pool) != TQ_OK) {
            fprintf(stderr, "could not start %ld threads\n", threads);
            return 1;
        }
        tq_engine_set_pool(&engine, pool);
    }

    int8_t logits[MAX_CLASSES];
    for (long i = 0; i < warmup; ++i) {
        tq_run(&engine, tiles + (size_t)(i % n_tiles) * tile_bytes, logits, NULL, NULL, NULL);
    }
    const long rss_loaded_kb = tq_peak_rss_kb();

    long s = 0;
    for (long i = 0; i < runs; ++i) {
        if (i % SAMPLE_EVERY == 0) {
            temp[s] = tq_read_sysfs_long(TQ_SYSFS_TEMP);
            freq[s] = tq_read_sysfs_long(TQ_SYSFS_FREQ);
            ++s;
        }
        const uint8_t *tile = tiles + (size_t)(i % n_tiles) * tile_bytes;
        const uint64_t t0 = tq_now_ns();
        st = tq_run(&engine, tile, logits, NULL, NULL, NULL);
        const uint64_t t1 = tq_now_ns();
        if (st != TQ_OK) {
            fprintf(stderr, "run %ld: %s\n", i, tq_status_str(st));
            return 1;
        }
        lat_ms[i] = (double)(t1 - t0) / 1e6;
    }
    temp[s] = tq_read_sysfs_long(TQ_SYSFS_TEMP);
    freq[s] = tq_read_sysfs_long(TQ_SYSFS_FREQ);
    ++s;

    const long rss_peak_kb = tq_peak_rss_kb();
    double op_ms[TQ_MAX_OPS];
    double *work = (double *)malloc(sizeof(double) * PROFILE_RUNS * TQ_MAX_OPS);
    if (work == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    profile_ops(&engine, tiles, tile_bytes, n_tiles, profile_runs(runs), work, op_ms);
    free(work);
    if (!write_json(argv[3], &model, arena_size, warmup, runs, n_tiles, lat_ms, temp, freq, s, rss_loaded_kb,
                    rss_peak_kb, op_ms, threads)) {
        fprintf(stderr, "%s: write failed\n", argv[3]);
        return 1;
    }
    printf("%ld runs written to %s (%s, %s kernels, %ld thread(s), %s)\n", runs, argv[3], tq_build_target(),
           tq_kernels_name(), threads, TQ_BUILD_FLAGS);

    tq_pool_destroy(pool);

    free(freq);
    free(temp);
    free(lat_ms);
    tq_free_aligned(arena);
    tq_free_aligned(tiles);
    tq_free_aligned(blob);
    return 0;
}
