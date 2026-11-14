/*
 * tq_bench: latency of the engine on real tiles, measured from C.
 *
 *   tq_bench <model.tq> <tiles.bin> <out.json> <warmup> <runs> [n_tiles]
 *
 * Batch 1, one thread. The first n_tiles tiles (default 64) of tiles.bin are
 * cycled through: `warmup` untimed inferences, then `runs` timed ones, each
 * timed alone with a monotonic clock. Only n_tiles tiles are loaded, so the
 * peak RSS reported is the engine's (binary, model, arena, a few tiles) and
 * not the 50 MB test set. The CPU temperature and clock are sampled every
 * SAMPLE_EVERY runs; scripts/bench_pi.py decides whether the run is valid.
 */

/* clock_gettime and getrusage are POSIX, not ISO C11: ask for them explicitly. */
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

static int write_json(const char *path, const tq_model *model, size_t arena, long warmup, long runs,
                      long n_tiles, const double *lat_ms, const long *temp, const long *freq, long n_samples,
                      long rss_loaded_kb, long rss_peak_kb)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        return 0;
    }
    fprintf(f, "{\n  \"engine\": \"tinyq\",\n  \"build_target\": \"%s\",\n  \"build_flags\": \"%s\",\n",
            tq_build_target(), TQ_BUILD_FLAGS);
    fprintf(f, "  \"threads\": 1,\n  \"n_ops\": %u,\n  \"arena_bytes\": %zu,\n", model->n_ops, arena);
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
    long warmup = 0, runs = 0, n_tiles = DEFAULT_TILES;
    if ((argc != 6 && argc != 7) || !parse_count(argv[4], 0, 1000000, &warmup)
        || !parse_count(argv[5], 2, 1000000, &runs) || (argc == 7 && !parse_count(argv[6], 1, 100000, &n_tiles))) {
        fprintf(stderr, "usage: %s <model.tq> <tiles.bin> <out.json> <warmup> <runs> [n_tiles]\n", argv[0]);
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
    if (!write_json(argv[3], &model, arena_size, warmup, runs, n_tiles, lat_ms, temp, freq, s, rss_loaded_kb,
                    rss_peak_kb)) {
        fprintf(stderr, "%s: write failed\n", argv[3]);
        return 1;
    }
    printf("%ld runs written to %s (%s, %s)\n", runs, argv[3], tq_build_target(), TQ_BUILD_FLAGS);

    free(freq);
    free(temp);
    free(lat_ms);
    tq_free_aligned(arena);
    tq_free_aligned(tiles);
    tq_free_aligned(blob);
    return 0;
}
