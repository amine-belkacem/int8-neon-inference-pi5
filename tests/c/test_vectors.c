/*
 * Layer-by-layer comparison with the Python reference.
 *
 *   test_vectors <model.tq> <vectors.bin>
 *
 * vectors.bin comes from scripts/gen_vectors.py:
 *   "TQV1" | u32 n_tiles | u32 n_ops | u32 tile_bytes | n_ops x u32 output bytes
 *   then per tile: the uint8 tile, then every op output of golden.py, in order.
 * For every tile and every op, the engine output must be byte-identical. On a
 * mismatch the first differing byte of that op is printed with both values.
 */

#include <string.h>

#include "tq/tinyq.h"
#include "tq_check.h"

typedef struct {
    const uint8_t *expected[TQ_MAX_OPS];
    size_t expected_bytes[TQ_MAX_OPS];
    size_t tile;
    int ops_checked;
} vec_ctx;

static uint32_t rd_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void compare(void *vctx, int op_index, const int8_t *out, size_t n_bytes)
{
    vec_ctx *ctx = (vec_ctx *)vctx;
    ++ctx->ops_checked;
    ++tq_check_count;
    if (n_bytes != ctx->expected_bytes[op_index]) {
        ++tq_check_failures;
        printf("ECHEC tuile %zu op %d: obtenu=%zu octets attendu=%zu\n", ctx->tile, op_index, n_bytes,
               ctx->expected_bytes[op_index]);
        return;
    }
    const int8_t *want = (const int8_t *)ctx->expected[op_index];
    for (size_t i = 0; i < n_bytes; ++i) {
        if (out[i] != want[i]) {
            ++tq_check_failures;
            printf("ECHEC tuile %zu op %d octet %zu: obtenu=%d attendu=%d\n", ctx->tile, op_index, i, out[i],
                   want[i]);
            return;
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        printf("usage: test_vectors <model.tq> <vectors.bin>\n");
        return 2;
    }
    uint8_t *blob = NULL, *vec = NULL;
    size_t blob_size = 0, vec_size = 0;
    static tq_model model;
    tq_engine engine;
    vec_ctx ctx;
    memset(&ctx, 0, sizeof ctx);

    if (tq_read_file(argv[1], &blob, &blob_size) != TQ_OK || tq_model_parse(blob, blob_size, &model) != TQ_OK
        || tq_read_file(argv[2], &vec, &vec_size) != TQ_OK || vec_size < 16 || memcmp(vec, "TQV1", 4) != 0) {
        printf("ECHEC lecture: modele ou vecteurs illisibles\n");
        return 1;
    }
    const size_t n_tiles = rd_u32(vec + 4);
    const size_t n_ops = rd_u32(vec + 8);
    const size_t tile_bytes = rd_u32(vec + 12);
    TQ_CHECK_EQ_INT("nombre d'ops des vecteurs", n_ops, model.n_ops);
    TQ_CHECK_EQ_INT("taille de tuile", tile_bytes, (size_t)model.in_h * model.in_w * model.in_c);
    if (tq_check_failures != 0 || 16 + 4 * n_ops > vec_size) {
        return tq_check_report("test_vectors");
    }

    size_t per_tile = tile_bytes;
    for (size_t i = 0; i < n_ops; ++i) {
        ctx.expected_bytes[i] = rd_u32(vec + 16 + 4 * i);
        per_tile += ctx.expected_bytes[i];
    }
    const uint8_t *p = vec + 16 + 4 * n_ops;
    TQ_CHECK_EQ_INT("taille du fichier", vec_size, (size_t)(p - vec) + n_tiles * per_tile);
    if (tq_check_failures != 0) {
        return tq_check_report("test_vectors");
    }

    const size_t arena_size = tq_arena_bytes(&model);
    void *arena = tq_alloc_aligned(arena_size);
    if (arena == NULL || tq_engine_init(&engine, &model, arena, arena_size) != TQ_OK) {
        printf("ECHEC init moteur\n");
        return 1;
    }

    /* Without a pool, then with 1 to TQ_MAX_THREADS threads: the bytes must
     * be the reference ones every time, whatever the split. */
    int8_t logits[64];
    const uint8_t *first_tile = p;
    for (int threads = 0; threads <= TQ_MAX_THREADS; ++threads) {
        tq_pool *pool = NULL;
        if (threads > 0 && tq_pool_create(threads, &pool) != TQ_OK) {
            printf("ECHEC creation du pool de %d threads\n", threads);
            return 1;
        }
        tq_engine_set_pool(&engine, pool);
        ctx.ops_checked = 0;
        p = first_tile;
        for (size_t t = 0; t < n_tiles; ++t, p += per_tile) {
            const uint8_t *q = p + tile_bytes;
            for (size_t i = 0; i < n_ops; ++i) {
                ctx.expected[i] = q;
                q += ctx.expected_bytes[i];
            }
            ctx.tile = t;
            TQ_CHECK_EQ_INT("tq_run", tq_run(&engine, p, logits, NULL, compare, &ctx), TQ_OK);
        }
        printf("%d thread(s)%s: %zu tiles x %zu ops compared (%d op outputs)\n", threads == 0 ? 1 : threads,
               threads == 0 ? ", no pool" : "", n_tiles, n_ops, ctx.ops_checked);
        TQ_CHECK_EQ_INT("ops comparees", (size_t)ctx.ops_checked, n_tiles * n_ops);
        tq_engine_set_pool(&engine, NULL);
        tq_pool_destroy(pool);
    }

    tq_free_aligned(arena);
    tq_free_aligned(vec);
    tq_free_aligned(blob);
    return tq_check_report("test_vectors");
}
