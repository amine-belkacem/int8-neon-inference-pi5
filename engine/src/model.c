/*
 * model.tq parser. The layout is documented in tools/tinyq/blob.py, which
 * writes the file; this side only reads it, and refuses anything it cannot
 * fully check. Fields are read byte by byte (little-endian), never through a
 * cast of the buffer, so there is no unaligned or strict-aliasing access.
 */

#include <stdint.h>
#include <string.h>

#include "tq/crc32.h"
#include "tq/tinyq.h"

#define TQ_MAGIC "TQM1"
#define TQ_FORMAT_VERSION 1u
#define HEADER_BYTES 24u
#define OP_ENTRY_BYTES 48u
#define CRC_BYTES 4u
#define NO_ARRAY 0xFFFFFFFFu
#define LUT_ENTRIES 256u
#define M0_MIN (INT32_C(1) << 30)
#define SHIFT_MIN 1
#define SHIFT_MAX 62
#define ZP_MIN (-128)
#define ZP_MAX 127

static uint16_t rd_u16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t rd_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t rd_i32(const uint8_t *p)
{
    const uint32_t u = rd_u32(p);
    int32_t v;
    memcpy(&v, &u, sizeof v); /* two's complement reinterpretation, well defined */
    return v;
}

static int16_t rd_i16(const uint8_t *p)
{
    const uint16_t u = rd_u16(p);
    int16_t v;
    memcpy(&v, &u, sizeof v);
    return v;
}

static int host_is_little_endian(void)
{
    const uint16_t probe = 1;
    uint8_t first;
    memcpy(&first, &probe, 1);
    return first == 1;
}

const char *tq_status_str(tq_status status)
{
    switch (status) {
    case TQ_OK: return "ok";
    case TQ_ERR_ARG: return "invalid argument";
    case TQ_ERR_TRUNCATED: return "file truncated";
    case TQ_ERR_CRC: return "CRC-32 mismatch";
    case TQ_ERR_MAGIC: return "not a model.tq file";
    case TQ_ERR_VERSION: return "unsupported model.tq version";
    case TQ_ERR_FORMAT: return "inconsistent model.tq content";
    case TQ_ERR_ARENA: return "arena too small or misaligned";
    case TQ_ERR_IO: return "file could not be read";
    }
    return "unknown status";
}

const char *tq_op_type_name(tq_op_type type)
{
    switch (type) {
    case TQ_OP_INPUT_LUT: return "INPUT_LUT";
    case TQ_OP_CONV3X3: return "CONV3X3";
    case TQ_OP_RELU_REQUANT: return "RELU_REQUANT";
    case TQ_OP_MAXPOOL2X2: return "MAXPOOL2X2";
    case TQ_OP_RELU_GAP_REQUANT: return "RELU_GAP_REQUANT";
    case TQ_OP_LINEAR: return "LINEAR";
    }
    return "UNKNOWN";
}

/* Locate an array of `count` elements of `elem` bytes in the data section. */
static tq_status locate(const uint8_t *data, uint32_t data_size, uint32_t offset, size_t count,
                        size_t elem, const void **out)
{
    if (offset == NO_ARRAY) {
        return TQ_ERR_FORMAT; /* every array this function is asked for is mandatory */
    }
    if (offset % elem != 0 || count > (SIZE_MAX / elem) || offset > data_size
        || count * elem > (size_t)(data_size - offset)) {
        return TQ_ERR_FORMAT;
    }
    *out = data + offset;
    return TQ_OK;
}

static int multiplier_ok(int32_t m0, int32_t shift)
{
    return m0 >= M0_MIN && shift >= SHIFT_MIN && shift <= SHIFT_MAX;
}

static tq_status check_per_channel(const tq_op *op)
{
    for (int c = 0; c < op->out_c; ++c) {
        if (!multiplier_ok(op->m0_pc[c], op->shift_pc[c])) {
            return TQ_ERR_FORMAT;
        }
    }
    return TQ_OK;
}

/* Worst-case |accumulator| for K int8 x int8 products plus the largest bias must fit in int32. */
static tq_status check_accumulator(const tq_op *op, int64_t k)
{
    int64_t max_bias = 0;
    for (int c = 0; c < op->out_c; ++c) {
        const int64_t b = op->bias[c] < 0 ? -(int64_t)op->bias[c] : op->bias[c];
        if (b > max_bias) {
            max_bias = b;
        }
    }
    return k * 128 * 128 + max_bias < ((int64_t)1 << 31) ? TQ_OK : TQ_ERR_FORMAT;
}

static tq_status parse_op(const uint8_t *e, const uint8_t *data, uint32_t data_size, tq_op *op)
{
    const void *p;
    tq_status st;
    const uint32_t off_w = rd_u32(e + 22);
    const uint32_t off_b = rd_u32(e + 26);
    const uint32_t off_m0 = rd_u32(e + 30);
    const uint32_t off_sh = rd_u32(e + 34);
    const uint32_t off_lut = rd_u32(e + 38);

    memset(op, 0, sizeof *op);
    op->type = (tq_op_type)e[0];
    op->in_h = rd_u16(e + 2);
    op->in_w = rd_u16(e + 4);
    op->in_c = rd_u16(e + 6);
    op->out_c = rd_u16(e + 8);
    op->zp_in = rd_i16(e + 10);
    op->zp_out = rd_i16(e + 12);
    op->m0 = rd_i32(e + 14);
    op->shift = rd_i16(e + 18);

    if (op->in_h == 0 || op->in_w == 0 || op->in_c == 0 || op->out_c == 0
        || op->zp_in < ZP_MIN || op->zp_in > ZP_MAX || op->zp_out < ZP_MIN || op->zp_out > ZP_MAX) {
        return TQ_ERR_FORMAT;
    }

    const size_t cin = op->in_c;
    const size_t cout = op->out_c;
    switch (op->type) {
    case TQ_OP_INPUT_LUT:
        if (cout != cin) {
            return TQ_ERR_FORMAT;
        }
        op->out_h = op->in_h;
        op->out_w = op->in_w;
        if ((st = locate(data, data_size, off_lut, cin * LUT_ENTRIES, 1, &p)) != TQ_OK) {
            return st;
        }
        op->lut = (const int8_t *)p;
        return TQ_OK;

    case TQ_OP_CONV3X3:
    case TQ_OP_LINEAR: {
        const size_t k = op->type == TQ_OP_CONV3X3 ? 9 * cin : cin;
        if (op->type == TQ_OP_CONV3X3) {
            op->out_h = op->in_h;
            op->out_w = op->in_w;
        } else {
            if (op->in_h != 1 || op->in_w != 1) {
                return TQ_ERR_FORMAT;
            }
            op->out_h = 1;
            op->out_w = 1;
        }
        if ((st = locate(data, data_size, off_w, cout * k, 1, &p)) != TQ_OK) {
            return st;
        }
        op->weights = (const int8_t *)p;
        if ((st = locate(data, data_size, off_b, cout, 4, &p)) != TQ_OK) {
            return st;
        }
        op->bias = (const int32_t *)p;
        if ((st = locate(data, data_size, off_m0, cout, 4, &p)) != TQ_OK) {
            return st;
        }
        op->m0_pc = (const int32_t *)p;
        if ((st = locate(data, data_size, off_sh, cout, 4, &p)) != TQ_OK) {
            return st;
        }
        op->shift_pc = (const int32_t *)p;
        if ((st = check_per_channel(op)) != TQ_OK) {
            return st;
        }
        return check_accumulator(op, (int64_t)k);
    }

    case TQ_OP_RELU_REQUANT:
    case TQ_OP_MAXPOOL2X2:
    case TQ_OP_RELU_GAP_REQUANT:
        if (cout != cin) {
            return TQ_ERR_FORMAT;
        }
        if (op->type == TQ_OP_MAXPOOL2X2) {
            if (op->in_h % 2 != 0 || op->in_w % 2 != 0) {
                return TQ_ERR_FORMAT;
            }
            op->out_h = (uint16_t)(op->in_h / 2);
            op->out_w = (uint16_t)(op->in_w / 2);
            return TQ_OK;
        }
        if (!multiplier_ok(op->m0, op->shift)) {
            return TQ_ERR_FORMAT;
        }
        if (op->type == TQ_OP_RELU_GAP_REQUANT) {
            /* the sum of in_h * in_w values up to 255 must fit in int32 */
            if ((int64_t)op->in_h * op->in_w * 255 >= ((int64_t)1 << 31)) {
                return TQ_ERR_FORMAT;
            }
            op->out_h = 1;
            op->out_w = 1;
        } else {
            op->out_h = op->in_h;
            op->out_w = op->in_w;
        }
        return TQ_OK;
    }
    return TQ_ERR_FORMAT; /* unknown op type */
}

tq_status tq_model_parse(const uint8_t *data, size_t size, tq_model *model)
{
    if (data == NULL || model == NULL || ((uintptr_t)data % TQ_ALIGN) != 0 || !host_is_little_endian()) {
        return TQ_ERR_ARG;
    }
    if (size < HEADER_BYTES + CRC_BYTES) {
        return TQ_ERR_TRUNCATED;
    }
    const size_t body = size - CRC_BYTES;
    if (tq_crc32(data, body) != rd_u32(data + body)) {
        return TQ_ERR_CRC;
    }
    if (memcmp(data, TQ_MAGIC, 4) != 0) {
        return TQ_ERR_MAGIC;
    }
    if (rd_u16(data + 4) != TQ_FORMAT_VERSION) {
        return TQ_ERR_VERSION;
    }

    memset(model, 0, sizeof *model);
    model->n_ops = rd_u16(data + 6);
    model->in_h = rd_u16(data + 8);
    model->in_w = rd_u16(data + 10);
    model->in_c = rd_u16(data + 12);
    model->n_classes = rd_u16(data + 14);
    const uint32_t data_offset = rd_u32(data + 16);
    const uint32_t data_size = rd_u32(data + 20);

    if (model->n_ops == 0 || model->n_ops > TQ_MAX_OPS
        || data_offset < HEADER_BYTES + (size_t)model->n_ops * OP_ENTRY_BYTES
        || data_offset % TQ_ALIGN != 0 || (size_t)data_offset + data_size != body) {
        return TQ_ERR_FORMAT;
    }

    for (uint16_t i = 0; i < model->n_ops; ++i) {
        tq_op *op = &model->ops[i];
        const tq_status st = parse_op(data + HEADER_BYTES + (size_t)i * OP_ENTRY_BYTES, data + data_offset,
                                      data_size, op);
        if (st != TQ_OK) {
            return st;
        }
        /* Each op must consume exactly what the previous one produced. */
        const tq_op *prev = i > 0 ? &model->ops[i - 1] : NULL;
        const uint16_t want_h = prev ? prev->out_h : model->in_h;
        const uint16_t want_w = prev ? prev->out_w : model->in_w;
        const uint16_t want_c = prev ? prev->out_c : model->in_c;
        const int32_t want_zp = prev ? prev->zp_out : op->zp_in;
        if (op->in_h != want_h || op->in_w != want_w || op->in_c != want_c || op->zp_in != want_zp) {
            return TQ_ERR_FORMAT;
        }
    }

    const tq_op *first = &model->ops[0];
    const tq_op *last = &model->ops[model->n_ops - 1];
    if (first->type != TQ_OP_INPUT_LUT || last->type != TQ_OP_LINEAR || last->out_c != model->n_classes) {
        return TQ_ERR_FORMAT;
    }
    for (uint16_t i = 1; i < model->n_ops; ++i) {
        if (model->ops[i].type == TQ_OP_INPUT_LUT) {
            return TQ_ERR_FORMAT;
        }
    }
    return TQ_OK;
}
