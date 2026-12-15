#include "tq/kernels.h"

#include <stddef.h>

#include "tq/requant.h"

void tq_input_lut_scalar(const tq_op *op, const uint8_t *tile, int8_t *out)
{
    const size_t pixels = (size_t)op->in_h * op->in_w;
    const size_t c = op->in_c;
    for (size_t i = 0; i < pixels; ++i) {
        for (size_t ch = 0; ch < c; ++ch) {
            out[i * c + ch] = op->lut[ch * 256 + tile[i * c + ch]];
        }
    }
}

/*
 * Direct 3x3 convolution, stride 1, padding 1, NHWC.
 *
 * Padding: the bias already contains -zp_in * sum(w), so a tap that falls
 * outside the image must contribute zp_in * w (the code of the real value 0),
 * not 0. Writing the padded value explicitly keeps that visible.
 */
void tq_conv3x3_scalar(const tq_op *op, const int8_t *in, int8_t *out)
{
    tq_conv3x3_scalar_range(op, in, out, 0, (size_t)op->out_h * op->out_w);
}

/* Output pixels p_begin .. p_end - 1 (row-major), so threads can share a layer. */
void tq_conv3x3_scalar_range(const tq_op *op, const int8_t *in, int8_t *out, size_t p_begin, size_t p_end)
{
    const int h = op->in_h;
    const int w = op->in_w;
    const int cin = op->in_c;
    const int cout = op->out_c;
    const int32_t zp_in = op->zp_in;

    for (size_t p = p_begin; p < p_end; ++p) {
        const int oy = (int)(p / (size_t)w);
        const int ox = (int)(p % (size_t)w);
        {
            int8_t *dst = out + p * (size_t)cout;
            for (int co = 0; co < cout; ++co) {
                const int8_t *w_co = op->weights + (size_t)co * 9u * (size_t)cin;
                int32_t acc = op->bias[co];
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = oy + ky - 1;
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = ox + kx - 1;
                        const int8_t *w_tap = w_co + (size_t)(ky * 3 + kx) * (size_t)cin;
                        if (iy < 0 || iy >= h || ix < 0 || ix >= w) {
                            for (int ci = 0; ci < cin; ++ci) {
                                acc += zp_in * w_tap[ci];
                            }
                        } else {
                            const int8_t *px = in + ((size_t)iy * (size_t)w + (size_t)ix) * (size_t)cin;
                            for (int ci = 0; ci < cin; ++ci) {
                                acc += (int32_t)px[ci] * (int32_t)w_tap[ci];
                            }
                        }
                    }
                }
                dst[co] = tq_sat8(tq_requant(acc, op->m0_pc[co], op->shift_pc[co]) + op->zp_out);
            }
        }
    }
}

void tq_relu_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out)
{
    tq_relu_requant_scalar_range(op, in, out, 0, (size_t)op->in_h * op->in_w * op->in_c);
}

/* Elements begin .. end - 1. */
void tq_relu_requant_scalar_range(const tq_op *op, const int8_t *in, int8_t *out, size_t begin, size_t end)
{
    for (size_t i = begin; i < end; ++i) {
        int32_t d = (int32_t)in[i] - op->zp_in;
        if (d < 0) {
            d = 0;
        }
        out[i] = tq_sat8(tq_requant(d, op->m0, op->shift) + op->zp_out);
    }
}

void tq_maxpool2x2_scalar(const tq_op *op, const int8_t *in, int8_t *out)
{
    const size_t w = op->in_w;
    const size_t c = op->in_c;
    const size_t oh = op->out_h;
    const size_t ow = op->out_w;
    for (size_t oy = 0; oy < oh; ++oy) {
        for (size_t ox = 0; ox < ow; ++ox) {
            const int8_t *p00 = in + ((2 * oy) * w + 2 * ox) * c;
            const int8_t *p01 = p00 + c;
            const int8_t *p10 = p00 + w * c;
            const int8_t *p11 = p10 + c;
            int8_t *dst = out + (oy * ow + ox) * c;
            for (size_t ch = 0; ch < c; ++ch) {
                int8_t m = p00[ch];
                if (p01[ch] > m) {
                    m = p01[ch];
                }
                if (p10[ch] > m) {
                    m = p10[ch];
                }
                if (p11[ch] > m) {
                    m = p11[ch];
                }
                dst[ch] = m;
            }
        }
    }
}

void tq_relu_gap_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out)
{
    const size_t pixels = (size_t)op->in_h * op->in_w;
    const size_t c = op->in_c;
    for (size_t ch = 0; ch < c; ++ch) {
        int32_t sum = 0; /* at most pixels * 255, checked against int32 by the parser */
        for (size_t i = 0; i < pixels; ++i) {
            const int32_t d = (int32_t)in[i * c + ch] - op->zp_in;
            if (d > 0) {
                sum += d;
            }
        }
        out[ch] = tq_sat8(tq_requant(sum, op->m0, op->shift) + op->zp_out);
    }
}

void tq_linear_scalar(const tq_op *op, const int8_t *in, int8_t *out, int32_t *acc_out)
{
    const int cin = op->in_c;
    for (int co = 0; co < op->out_c; ++co) {
        const int8_t *w_row = op->weights + (size_t)co * (size_t)cin;
        int32_t acc = op->bias[co];
        for (int ci = 0; ci < cin; ++ci) {
            acc += (int32_t)in[ci] * (int32_t)w_row[ci];
        }
        if (acc_out != NULL) {
            acc_out[co] = acc;
        }
        out[co] = tq_sat8(tq_requant(acc, op->m0_pc[co], op->shift_pc[co]) + op->zp_out);
    }
}
