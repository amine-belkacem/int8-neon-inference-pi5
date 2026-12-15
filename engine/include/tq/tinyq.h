#ifndef TQ_TINYQ_H
#define TQ_TINYQ_H

/*
 * Public API of the engine.
 *
 *   1. Read model.tq into a 16-byte aligned buffer (tq_read_file does that).
 *   2. tq_model_parse() checks it and builds a table of pointers into the
 *      buffer. Nothing is copied, nothing is allocated.
 *   3. Give tq_engine_init() an arena of tq_arena_bytes() bytes.
 *   4. tq_run() as many times as needed. It never allocates.
 *
 * Activations are int8, NHWC. The arithmetic is defined by
 * tools/tinyq/golden.py; the tests check this engine against it byte for byte.
 */

#include <stddef.h>
#include <stdint.h>

#define TQ_MAX_OPS 64
#define TQ_ALIGN 16

typedef enum {
    TQ_OK = 0,
    TQ_ERR_ARG,       /* NULL pointer, misaligned buffer, bad size */
    TQ_ERR_TRUNCATED, /* file shorter than its header says */
    TQ_ERR_CRC,       /* stored CRC-32 does not match the content */
    TQ_ERR_MAGIC,     /* not a model.tq file */
    TQ_ERR_VERSION,   /* model.tq from another format version */
    TQ_ERR_FORMAT,    /* fields inconsistent: shapes, offsets, multipliers... */
    TQ_ERR_ARENA,     /* arena too small or misaligned */
    TQ_ERR_IO         /* file could not be read */
} tq_status;

typedef enum {
    TQ_OP_INPUT_LUT = 1,
    TQ_OP_CONV3X3 = 2,
    TQ_OP_RELU_REQUANT = 3,
    TQ_OP_MAXPOOL2X2 = 4,
    TQ_OP_RELU_GAP_REQUANT = 5,
    TQ_OP_LINEAR = 6
} tq_op_type;

typedef struct {
    tq_op_type type;
    uint16_t in_h, in_w, in_c;
    uint16_t out_h, out_w, out_c;
    int32_t zp_in, zp_out;
    int32_t m0;        /* scalar requantization (RELU_REQUANT, RELU_GAP_REQUANT) */
    int32_t shift;
    const int8_t *weights;      /* conv: [Cout][3][3][Cin], linear: [Cout][Cin] */
    const int32_t *bias;        /* zero-point term already folded in */
    const int32_t *m0_pc;       /* per output channel */
    const int32_t *shift_pc;
    const int8_t *lut;          /* [C][256] */
} tq_op;

typedef struct {
    uint16_t n_ops;
    uint16_t in_h, in_w, in_c;
    uint16_t n_classes;
    tq_op ops[TQ_MAX_OPS];
} tq_model;

/* Most threads one engine can use: the Pi 5 has 4 cores. */
#define TQ_MAX_THREADS 4

/* Worker threads, created once at load time (engine/src/pool_create.c). */
typedef struct tq_pool tq_pool;

typedef struct {
    const tq_model *model;
    tq_pool *pool;  /* NULL: everything on the calling thread */
    int8_t *buf[2]; /* ping-pong activation buffers inside the arena */
    /* NEON build only (NULL otherwise), both inside the arena and filled by
     * tq_engine_init: per op, the conv weights and requantization constants
     * re-laid out for the SDOT kernel, or the 256-byte ReLU-requant table;
     * and the conv scratch (padding row or im2col rows), one per thread,
     * scratch_stride bytes apart. */
    int8_t *scratch;
    size_t scratch_stride;
    const int8_t *packed[TQ_MAX_OPS];
} tq_engine;

/* Called after each op with its output, for layer-by-layer tests. May be NULL. */
typedef void (*tq_op_hook)(void *ctx, int op_index, const int8_t *out, size_t n_bytes);

/* sizeof(tq_op), sizeof(tq_model), sizeof(tq_engine): lets bindings (ctypes) check their layout. */
void tq_abi_sizes(size_t sizes[3]);

const char *tq_status_str(tq_status status);
const char *tq_op_type_name(tq_op_type type);

/* Load-time allocation, 16-byte aligned (model buffer, arena). Never called by tq_run. */
void *tq_alloc_aligned(size_t size);
void tq_free_aligned(void *p);

/* Read a whole file into a buffer from tq_alloc_aligned. Release it with tq_free_aligned. */
tq_status tq_read_file(const char *path, uint8_t **data, size_t *size);

/* Check the blob and fill `model` with pointers into `data`, which must outlive it. */
tq_status tq_model_parse(const uint8_t *data, size_t size, tq_model *model);

/* Number of bytes of the largest op output (one ping-pong buffer, before alignment). */
size_t tq_max_activation_bytes(const tq_model *model);

/*
 * Arena size needed by tq_engine_init: two 16-byte aligned activation buffers,
 * plus, in the NEON build, the re-laid-out conv weights and the im2col scratch.
 */
size_t tq_arena_bytes(const tq_model *model);

/* Which kernels this library runs: "scalar" or "neon-sdot". */
const char *tq_kernels_name(void);

tq_status tq_engine_init(tq_engine *engine, const tq_model *model, void *arena, size_t arena_size);

/*
 * Threads. tq_pool_create starts n_threads - 1 workers (n_threads from 1 to
 * TQ_MAX_THREADS); the thread that calls tq_run is the n-th. Load time only:
 * it allocates, tq_run never does. Each conv and ReLU-requant is split into
 * contiguous blocks of output pixels, one per thread, and every output is
 * computed exactly as with one thread, so the bytes do not depend on
 * n_threads. Workers spin briefly between ops, then sleep. One pool serves
 * one engine at a time.
 */
tq_status tq_pool_create(int n_threads, tq_pool **pool);
void tq_pool_destroy(tq_pool *pool);
int tq_pool_threads(const tq_pool *pool); /* 1 for NULL */
void tq_engine_set_pool(tq_engine *engine, tq_pool *pool);

/*
 * One inference on a uint8 tile (in_h x in_w x in_c, HWC). Writes the int8
 * logits (n_classes values) and, if head_acc is not NULL, the int32 head
 * accumulators before requantization.
 */
tq_status tq_run(const tq_engine *engine, const uint8_t *tile, int8_t *logits, int32_t *head_acc,
                 tq_op_hook hook, void *hook_ctx);

#endif /* TQ_TINYQ_H */
