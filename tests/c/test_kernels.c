/*
 * Scalar kernels on inputs small enough to check by hand. Same cases as
 * tests/python/test_golden_ops.py, so the C and Python sides are pinned to the
 * same hand-computed numbers, independently of each other.
 */

#include <string.h>

#include "tq/kernels.h"
#include "tq_check.h"

#define ONE_M0 1073741824 /* with shift 30: M = 1 */
#define HALF_M0 1073741824 /* with shift 31: M = 0.5 */

static tq_op conv_op(const int8_t *w, const int32_t *bias, const int32_t *m0, const int32_t *sh, int h, int wd,
                     int cin, int cout, int zp_in, int zp_out)
{
    tq_op op;
    memset(&op, 0, sizeof op);
    op.type = TQ_OP_CONV3X3;
    op.in_h = op.out_h = (uint16_t)h;
    op.in_w = op.out_w = (uint16_t)wd;
    op.in_c = (uint16_t)cin;
    op.out_c = (uint16_t)cout;
    op.zp_in = zp_in;
    op.zp_out = zp_out;
    op.weights = w;
    op.bias = bias;
    op.m0_pc = m0;
    op.shift_pc = sh;
    return op;
}

static void test_conv_padding_uses_zero_point(void)
{
    /* 1x1 input x = 10, zp_in = -3, weights 2 at the centre and 1 elsewhere.
     * Folded bias = 0 - (-3) * 10 = 30. Padding taps carry zp_in = -3:
     * 10*2 + 8*(-3)*1 = -4, acc = -4 + 30 = 26 = (10 - (-3)) * 2.
     * M = 0.5 -> 13, + zp_out 5 -> 18. Padding with 0 would give 50 -> 30. */
    const int8_t w[9] = {1, 1, 1, 1, 2, 1, 1, 1, 1};
    const int32_t bias[1] = {30}, m0[1] = {HALF_M0}, sh[1] = {31};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, -3, 5);
    const int8_t in[1] = {10};
    int8_t out[1] = {0};
    tq_conv3x3_scalar(&op, in, out);
    TQ_CHECK_EQ_INT("conv padding zp", out[0], 18);
}

static void test_conv_tap_order(void)
{
    /* One-hot weight at (ky=0, kx=2): out(y, x) = in(y - 1, x + 1), 0 outside.
     * Input [[1, 2], [3, 4]] -> [[0, 0], [2, 0]]. */
    int8_t w[9] = {0};
    w[0 * 3 + 2] = 1;
    const int32_t bias[1] = {0}, m0[1] = {ONE_M0}, sh[1] = {30};
    const tq_op op = conv_op(w, bias, m0, sh, 2, 2, 1, 1, 0, 0);
    const int8_t in[4] = {1, 2, 3, 4};
    int8_t out[4] = {9, 9, 9, 9};
    tq_conv3x3_scalar(&op, in, out);
    const int8_t expected[4] = {0, 0, 2, 0};
    for (int i = 0; i < 4; ++i) {
        TQ_CHECK_EQ_INT("conv ordre des taps", out[i], expected[i]);
    }
}

static void test_conv_two_channels_nhwc(void)
{
    /* 1x1 input, Cin = 2 (x = [3, -4]), Cout = 2. Only centre taps non-zero:
     * channel 0 weights [1, 1] -> 3 - 4 = -1 ; channel 1 weights [2, -1] -> 6 + 4 = 10.
     * Biases [5, 0], M = 1, zp 0 -> [4, 10]. Checks the [Cout][3][3][Cin] layout. */
    int8_t w[2 * 9 * 2] = {0};
    w[0 * 18 + 4 * 2 + 0] = 1;
    w[0 * 18 + 4 * 2 + 1] = 1;
    w[1 * 18 + 4 * 2 + 0] = 2;
    w[1 * 18 + 4 * 2 + 1] = -1;
    const int32_t bias[2] = {5, 0}, m0[2] = {ONE_M0, ONE_M0}, sh[2] = {30, 30};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 2, 2, 0, 0);
    const int8_t in[2] = {3, -4};
    int8_t out[2] = {0, 0};
    tq_conv3x3_scalar(&op, in, out);
    TQ_CHECK_EQ_INT("conv canal 0", out[0], 4);
    TQ_CHECK_EQ_INT("conv canal 1", out[1], 10);
}

static void test_conv_saturates(void)
{
    /* 127 * 127 = 16129 at the centre (padding zp 0), M = 1 -> saturates to 127. */
    int8_t w[9];
    memset(w, 127, sizeof w);
    const int32_t bias[1] = {0}, m0[1] = {ONE_M0}, sh[1] = {30};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, 0, 0);
    const int8_t in[1] = {127};
    int8_t out[1] = {0};
    tq_conv3x3_scalar(&op, in, out);
    TQ_CHECK_EQ_INT("conv saturation", out[0], 127);
}

static void test_relu_requant(void)
{
    /* zp_in 9: [-5, 9, 20] - 9 = [-14, 0, 11] -> ReLU [0, 0, 11] -> * 0.5 = [0, 0, 5.5 -> 6] - 128 */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 1;
    op.in_c = op.out_c = 3;
    op.zp_in = 9;
    op.zp_out = -128;
    op.m0 = HALF_M0;
    op.shift = 31;
    const int8_t in[3] = {-5, 9, 20};
    int8_t out[3];
    tq_relu_requant_scalar(&op, in, out);
    TQ_CHECK_EQ_INT("relu requant [0]", out[0], -128);
    TQ_CHECK_EQ_INT("relu requant [1]", out[1], -128);
    TQ_CHECK_EQ_INT("relu requant [2]", out[2], -122);
}

static void test_maxpool(void)
{
    /* 4x4, 1 channel, 0..15 row by row: block maxima 5, 7, 13, 15. Then 2 channels
     * interleaved (NHWC) with the second channel negated: maxima -0, -2, -8, -10. */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 4;
    op.in_c = op.out_c = 1;
    op.out_h = op.out_w = 2;
    int8_t in[32], out[8];
    for (int i = 0; i < 16; ++i) {
        in[i] = (int8_t)i;
    }
    tq_maxpool2x2_scalar(&op, in, out);
    const int8_t expected[4] = {5, 7, 13, 15};
    for (int i = 0; i < 4; ++i) {
        TQ_CHECK_EQ_INT("maxpool 1 canal", out[i], expected[i]);
    }
    op.in_c = op.out_c = 2;
    for (int i = 0; i < 16; ++i) {
        in[2 * i] = (int8_t)i;
        in[2 * i + 1] = (int8_t)-i;
    }
    tq_maxpool2x2_scalar(&op, in, out);
    const int8_t expected2[8] = {5, 0, 7, -2, 13, -8, 15, -10};
    for (int i = 0; i < 8; ++i) {
        TQ_CHECK_EQ_INT("maxpool 2 canaux", out[i], expected2[i]);
    }
}

static void test_relu_gap(void)
{
    /* 2x2, [10, 20, 30, 40], zp_in 20 -> [0, 0, 10, 20], sum 30, * 0.25 = 7.5 -> 8, - 128 = -120 */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 2;
    op.in_c = op.out_c = 1;
    op.zp_in = 20;
    op.zp_out = -128;
    op.m0 = HALF_M0;
    op.shift = 32;
    const int8_t in[4] = {10, 20, 30, 40};
    int8_t out[1];
    tq_relu_gap_requant_scalar(&op, in, out);
    TQ_CHECK_EQ_INT("relu gap", out[0], -120);
}

static void test_linear(void)
{
    /* x = [1, 2, 3]: row [1, 0, -1] + 0 = -2 ; row [2, 2, 2] + 1 = 13 ; M = 1 */
    const int8_t w[6] = {1, 0, -1, 2, 2, 2};
    const int32_t bias[2] = {0, 1}, m0[2] = {ONE_M0, ONE_M0}, sh[2] = {30, 30};
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 1;
    op.in_c = 3;
    op.out_c = 2;
    op.weights = w;
    op.bias = bias;
    op.m0_pc = m0;
    op.shift_pc = sh;
    const int8_t in[3] = {1, 2, 3};
    int8_t out[2];
    int32_t acc[2];
    tq_linear_scalar(&op, in, out, acc);
    TQ_CHECK_EQ_INT("linear [0]", out[0], -2);
    TQ_CHECK_EQ_INT("linear [1]", out[1], 13);
    TQ_CHECK_EQ_INT("linear acc [1]", acc[1], 13);
}

static void test_input_lut(void)
{
    /* LUT that maps pixel p of channel c to (p + c) - 128 (wrapping not needed for these values). */
    static int8_t lut[3 * 256];
    for (int c = 0; c < 3; ++c) {
        for (int p = 0; p < 256; ++p) {
            lut[c * 256 + p] = (int8_t)((p + c > 255 ? 255 : p + c) - 128);
        }
    }
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 1;
    op.in_c = op.out_c = 3;
    op.lut = lut;
    const uint8_t tile[3] = {0, 100, 200};
    int8_t out[3];
    tq_input_lut_scalar(&op, tile, out);
    /* R: 0 + 0 - 128 = -128 ; G: 100 + 1 - 128 = -27 ; B: 200 + 2 - 128 = 74 */
    TQ_CHECK_EQ_INT("lut R", out[0], -128);
    TQ_CHECK_EQ_INT("lut G", out[1], -27);
    TQ_CHECK_EQ_INT("lut B", out[2], 74);
}

int main(void)
{
    test_conv_padding_uses_zero_point();
    test_conv_tap_order();
    test_conv_two_channels_nhwc();
    test_conv_saturates();
    test_relu_requant();
    test_maxpool();
    test_relu_gap();
    test_linear();
    test_input_lut();
    return tq_check_report("test_kernels");
}
