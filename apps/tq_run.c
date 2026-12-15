/*
 * tq_run: run the engine on a file of raw tiles and record what it computed.
 *
 *   tq_run <model.tq> <tiles.bin> <out.bin> [threads]
 *
 * tiles.bin is N tiles of in_h x in_w x in_c bytes back to back
 * (scripts/check_bitexact.py writes it from data/test_tiles.npz). For each
 * tile, out.bin gets:
 *   n_ops     x u32    CRC-32 of each op's output (little-endian)
 *   n_classes x int8   logits
 *   n_classes x int32  head accumulators (little-endian)
 * The CRCs let the Python side check every layer of every tile without
 * writing gigabytes of activations.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tq/build_info.h"
#include "tq/crc32.h"
#include "tq/tinyq.h"

#define MAX_CLASSES 64

typedef struct {
    uint32_t crc[TQ_MAX_OPS];
} crc_ctx;

static void record_crc(void *ctx, int op_index, const int8_t *out, size_t n_bytes)
{
    ((crc_ctx *)ctx)->crc[op_index] = tq_crc32(out, n_bytes);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static int run_all(const tq_model *model, const tq_engine *engine, const uint8_t *tiles, size_t n_tiles,
                   FILE *out)
{
    const size_t tile_bytes = (size_t)model->in_h * model->in_w * model->in_c;
    uint8_t record[TQ_MAX_OPS * 4 + MAX_CLASSES * 5];
    const size_t record_bytes = (size_t)model->n_ops * 4 + (size_t)model->n_classes * 5;
    int8_t logits[MAX_CLASSES];
    int32_t acc[MAX_CLASSES];
    crc_ctx ctx;

    for (size_t t = 0; t < n_tiles; ++t) {
        const tq_status st = tq_run(engine, tiles + t * tile_bytes, logits, acc, record_crc, &ctx);
        if (st != TQ_OK) {
            fprintf(stderr, "tile %zu: %s\n", t, tq_status_str(st));
            return 1;
        }
        uint8_t *p = record;
        for (int i = 0; i < model->n_ops; ++i, p += 4) {
            put_u32(p, ctx.crc[i]);
        }
        memcpy(p, logits, model->n_classes);
        p += model->n_classes;
        for (int c = 0; c < model->n_classes; ++c, p += 4) {
            put_u32(p, (uint32_t)acc[c]);
        }
        if (fwrite(record, 1, record_bytes, out) != record_bytes) {
            fprintf(stderr, "write failed\n");
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    uint8_t *blob = NULL;
    uint8_t *tiles = NULL;
    void *arena = NULL;
    FILE *out = NULL;
    size_t blob_size = 0;
    size_t tiles_size = 0;
    tq_model model;
    tq_engine engine;
    tq_status st;
    int rc = 1;

    long threads = 1;
    if (argc == 5) {
        char *end = NULL;
        threads = strtol(argv[4], &end, 10);
        if (end == argv[4] || *end != '\0' || threads < 1 || threads > TQ_MAX_THREADS) {
            argc = 0; /* falls into the usage message */
        }
    }
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s <model.tq> <tiles.bin> <out.bin> [threads 1-%d]\n", argv[0], TQ_MAX_THREADS);
        return 2;
    }
    tq_pool *pool = NULL;
    if ((st = tq_read_file(argv[1], &blob, &blob_size)) != TQ_OK
        || (st = tq_model_parse(blob, blob_size, &model)) != TQ_OK) {
        fprintf(stderr, "%s: %s\n", argv[1], tq_status_str(st));
    } else if (model.n_classes > MAX_CLASSES) {
        fprintf(stderr, "%s: %u classes, at most %d supported\n", argv[1], model.n_classes, MAX_CLASSES);
    } else if ((st = tq_read_file(argv[2], &tiles, &tiles_size)) != TQ_OK) {
        fprintf(stderr, "%s: %s\n", argv[2], tq_status_str(st));
    } else {
        const size_t tile_bytes = (size_t)model.in_h * model.in_w * model.in_c;
        const size_t arena_size = tq_arena_bytes(&model);
        if (tiles_size == 0 || tiles_size % tile_bytes != 0) {
            fprintf(stderr, "%s: %zu bytes is not a whole number of %zu-byte tiles\n", argv[2], tiles_size,
                    tile_bytes);
        } else if ((arena = tq_alloc_aligned(arena_size)) == NULL
                   || (st = tq_engine_init(&engine, &model, arena, arena_size)) != TQ_OK) {
            fprintf(stderr, "engine init: %s\n", arena == NULL ? "out of memory" : tq_status_str(st));
        } else if (threads > 1 && tq_pool_create((int)threads, &pool) != TQ_OK) {
            fprintf(stderr, "could not start %ld threads\n", threads);
        } else if ((out = fopen(argv[3], "wb")) == NULL) {
            fprintf(stderr, "%s: cannot open for writing\n", argv[3]);
        } else {
            tq_engine_set_pool(&engine, pool);
            rc = run_all(&model, &engine, tiles, tiles_size / tile_bytes, out);
            if (fclose(out) != 0) {
                rc = 1;
            }
            if (rc == 0) {
                printf("%zu tiles, %u ops, arena %zu bytes, build %s, %s kernels, %ld thread(s)\n",
                       tiles_size / tile_bytes, model.n_ops, arena_size, tq_build_target(), tq_kernels_name(), threads);
            }
        }
    }
    tq_pool_destroy(pool);
    tq_free_aligned(arena);
    tq_free_aligned(tiles);
    tq_free_aligned(blob);
    return rc;
}
