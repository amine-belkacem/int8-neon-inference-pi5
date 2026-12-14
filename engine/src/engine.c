#include <stddef.h>
#include <stdint.h>

#include "tq/kernels.h"
#include "tq/tinyq.h"

static size_t align_up(size_t n)
{
    return (n + TQ_ALIGN - 1) / TQ_ALIGN * TQ_ALIGN;
}

static size_t op_output_bytes(const tq_op *op)
{
    return (size_t)op->out_h * op->out_w * op->out_c;
}

void tq_abi_sizes(size_t sizes[3])
{
    sizes[0] = sizeof(tq_op);
    sizes[1] = sizeof(tq_model);
    sizes[2] = sizeof(tq_engine);
}

const char *tq_kernels_name(void)
{
#ifdef TQ_KERNELS_NEON
    return "neon-sdot";
#else
    return "scalar";
#endif
}

size_t tq_max_activation_bytes(const tq_model *model)
{
    size_t max = 0;
    for (uint16_t i = 0; i < model->n_ops; ++i) {
        const size_t n = op_output_bytes(&model->ops[i]);
        if (n > max) {
            max = n;
        }
    }
    return max;
}

#ifdef TQ_KERNELS_NEON
/* Per-op block written at init: re-laid-out conv weights, or a ReLU-requant table. */
static size_t neon_packed_bytes(const tq_op *op)
{
    switch (op->type) {
    case TQ_OP_CONV3X3: return align_up(tq_conv3x3_neon_packed_bytes(op));
    case TQ_OP_RELU_REQUANT: return TQ_RELU_LUT_BYTES;
    default: return 0;
    }
}

/* Bytes of all per-op blocks and of the largest conv scratch. */
static void neon_extra_bytes(const tq_model *model, size_t *packed, size_t *scratch)
{
    *packed = 0;
    *scratch = 0;
    for (uint16_t i = 0; i < model->n_ops; ++i) {
        const tq_op *op = &model->ops[i];
        *packed += neon_packed_bytes(op);
        if (op->type == TQ_OP_CONV3X3) {
            const size_t s = tq_conv3x3_neon_scratch_bytes(op);
            if (s > *scratch) {
                *scratch = s;
            }
        }
    }
}
#endif

size_t tq_arena_bytes(const tq_model *model)
{
    size_t total = 2 * align_up(tq_max_activation_bytes(model));
#ifdef TQ_KERNELS_NEON
    size_t packed = 0, scratch = 0;
    neon_extra_bytes(model, &packed, &scratch);
    total += packed + align_up(scratch);
#endif
    return total;
}

tq_status tq_engine_init(tq_engine *engine, const tq_model *model, void *arena, size_t arena_size)
{
    if (engine == NULL || model == NULL || arena == NULL) {
        return TQ_ERR_ARG;
    }
    if (((uintptr_t)arena % TQ_ALIGN) != 0 || arena_size < tq_arena_bytes(model)) {
        return TQ_ERR_ARENA;
    }
    int8_t *p = (int8_t *)arena;
    const size_t act = align_up(tq_max_activation_bytes(model));
    engine->model = model;
    engine->buf[0] = p;
    engine->buf[1] = p + act;
    engine->scratch = NULL;
    for (int i = 0; i < TQ_MAX_OPS; ++i) {
        engine->packed[i] = NULL;
    }
#ifdef TQ_KERNELS_NEON
    p += 2 * act;
    /* Load time: the only place weights are re-laid out and tables are built. */
    for (uint16_t i = 0; i < model->n_ops; ++i) {
        const tq_op *op = &model->ops[i];
        if (op->type == TQ_OP_CONV3X3) {
            tq_conv3x3_neon_pack(op, p);
        } else if (op->type == TQ_OP_RELU_REQUANT) {
            tq_relu_requant_neon_build_lut(op, p);
        } else {
            continue;
        }
        engine->packed[i] = p;
        p += neon_packed_bytes(op);
    }
    engine->scratch = p;
#endif
    return TQ_OK;
}

tq_status tq_run(const tq_engine *engine, const uint8_t *tile, int8_t *logits, int32_t *head_acc,
                 tq_op_hook hook, void *hook_ctx)
{
    if (engine == NULL || engine->model == NULL || tile == NULL || logits == NULL) {
        return TQ_ERR_ARG;
    }
    const tq_model *model = engine->model;
    const int8_t *in = NULL;
    int next = 0;

    for (int i = 0; i < model->n_ops; ++i) {
        const tq_op *op = &model->ops[i];
        /* The last op writes straight into the caller's logits buffer. */
        int8_t *out = (i == model->n_ops - 1) ? logits : engine->buf[next];

        switch (op->type) {
        case TQ_OP_INPUT_LUT: tq_input_lut_scalar(op, tile, out); break;
#ifdef TQ_KERNELS_NEON
        case TQ_OP_CONV3X3: tq_conv3x3_neon(op, engine->packed[i], engine->scratch, in, out); break;
        case TQ_OP_RELU_REQUANT: tq_relu_requant_neon(op, engine->packed[i], in, out); break;
        case TQ_OP_MAXPOOL2X2: tq_maxpool2x2_neon(op, in, out); break;
#else
        case TQ_OP_CONV3X3: tq_conv3x3_scalar(op, in, out); break;
        case TQ_OP_RELU_REQUANT: tq_relu_requant_scalar(op, in, out); break;
        case TQ_OP_MAXPOOL2X2: tq_maxpool2x2_scalar(op, in, out); break;
#endif
        case TQ_OP_RELU_GAP_REQUANT: tq_relu_gap_requant_scalar(op, in, out); break;
        case TQ_OP_LINEAR: tq_linear_scalar(op, in, out, head_acc); break;
        default: return TQ_ERR_FORMAT; /* cannot happen after tq_model_parse */
        }

        if (hook != NULL) {
            hook(hook_ctx, i, out, op_output_bytes(op));
        }
        in = out;
        next ^= 1;
    }
    return TQ_OK;
}
