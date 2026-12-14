/*
 * NEON + SDOT kernels (TQ_KERNELS=neon builds only).
 *
 * 1. The hand-computed cases of test_kernels.c, run through the NEON kernels:
 *    same inputs, same expected numbers.
 * 2. The weight re-layout, checked byte by byte on a case small enough to
 *    write out by hand.
 * 3. NEON against scalar on random shapes and values, byte for byte: odd
 *    channel counts, Cout not a multiple of 16, pixel counts not a multiple
 *    of 4, extreme shifts and zero-points. The scalar kernels are themselves
 *    pinned to the Python reference by test_kernels and test_vectors.
 */

#include <stdlib.h>
#include <string.h>

#include "tq/kernels.h"
#include "tq_check.h"

#define ONE_M0 1073741824 /* with shift 30: M = 1 */
#define HALF_M0 1073741824 /* with shift 31: M = 0.5 */

/* ---------------------------------------------------------------- helpers */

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

/* Packs the weights into a 16-byte aligned buffer and runs the NEON conv. */
static void conv_neon(const tq_op *op, const int8_t *in, int8_t *out)
{
    int8_t *packed = (int8_t *)tq_alloc_aligned(tq_conv3x3_neon_packed_bytes(op));
    int8_t *scratch = (int8_t *)tq_alloc_aligned(tq_conv3x3_neon_scratch_bytes(op));
    if (packed == NULL || scratch == NULL) {
        printf("ECHEC allocation de test\n");
        exit(1);
    }
    tq_conv3x3_neon_pack(op, packed);
    tq_conv3x3_neon(op, packed, scratch, in, out);
    tq_free_aligned(scratch);
    tq_free_aligned(packed);
}

/* Small deterministic generator (64-bit LCG, high bits), so a failure can be replayed. */
static uint64_t rng_state = 0x2545F4914F6CDD1DULL;

static uint32_t rng_u32(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

static int32_t rng_range(int32_t lo, int32_t hi) /* inclusive */
{
    return lo + (int32_t)(rng_u32() % (uint32_t)(hi - lo + 1));
}

static void fill_int8(int8_t *p, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        p[i] = (int8_t)rng_range(-128, 127);
    }
}

/* Shifts from the extremes the parser allows down to min_shift. min_shift 1
 * mixes both requantization paths; 32 sends every block through the fast one. */
static int32_t random_shift_from(int32_t min_shift)
{
    const uint32_t r = rng_u32() % 10;
    if (r == 0) {
        return min_shift;
    }
    if (r == 1) {
        return 62;
    }
    return rng_range(min_shift > 8 ? min_shift : 8, 45);
}

static int32_t random_shift(void)
{
    return random_shift_from(1);
}

static int32_t random_m0(void)
{
    return rng_range(1 << 30, 0x7FFFFFFF);
}

/* -------------------------------------------------------- hand-computed */

static void test_hand_conv_padding_uses_zero_point(void)
{
    /* Same case as test_kernels.c: expected 18 (padding with 0 would give 30). */
    const int8_t w[9] = {1, 1, 1, 1, 2, 1, 1, 1, 1};
    const int32_t bias[1] = {30}, m0[1] = {HALF_M0}, sh[1] = {31};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, -3, 5);
    const int8_t in[1] = {10};
    int8_t out[1] = {0};
    conv_neon(&op, in, out);
    TQ_CHECK_EQ_INT("neon conv padding zp", out[0], 18);
}

static void test_hand_conv_tap_order(void)
{
    /* out(y, x) = in(y - 1, x + 1): [[1, 2], [3, 4]] -> [[0, 0], [2, 0]] */
    int8_t w[9] = {0};
    w[0 * 3 + 2] = 1;
    const int32_t bias[1] = {0}, m0[1] = {ONE_M0}, sh[1] = {30};
    const tq_op op = conv_op(w, bias, m0, sh, 2, 2, 1, 1, 0, 0);
    const int8_t in[4] = {1, 2, 3, 4};
    int8_t out[4] = {9, 9, 9, 9};
    conv_neon(&op, in, out);
    const int8_t expected[4] = {0, 0, 2, 0};
    for (int i = 0; i < 4; ++i) {
        TQ_CHECK_EQ_INT("neon conv ordre des taps", out[i], expected[i]);
    }
}

static void test_hand_conv_two_channels(void)
{
    /* x = [3, -4]; channel 0 weights [1, 1] + 5 -> 4 ; channel 1 weights [2, -1] -> 10 */
    int8_t w[2 * 9 * 2] = {0};
    w[0 * 18 + 4 * 2 + 0] = 1;
    w[0 * 18 + 4 * 2 + 1] = 1;
    w[1 * 18 + 4 * 2 + 0] = 2;
    w[1 * 18 + 4 * 2 + 1] = -1;
    const int32_t bias[2] = {5, 0}, m0[2] = {ONE_M0, ONE_M0}, sh[2] = {30, 30};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 2, 2, 0, 0);
    const int8_t in[2] = {3, -4};
    int8_t out[2] = {0, 0};
    conv_neon(&op, in, out);
    TQ_CHECK_EQ_INT("neon conv canal 0", out[0], 4);
    TQ_CHECK_EQ_INT("neon conv canal 1", out[1], 10);
}

static void test_hand_conv_saturates(void)
{
    /* 127 * 127 = 16129, M = 1 -> 127; and -128 * 127 = -16256 -> -128 */
    int8_t w[9];
    memset(w, 127, sizeof w);
    const int32_t bias[1] = {0}, m0[1] = {ONE_M0}, sh[1] = {30};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, 0, 0);
    int8_t in[1] = {127};
    int8_t out[1] = {0};
    conv_neon(&op, in, out);
    TQ_CHECK_EQ_INT("neon conv saturation haute", out[0], 127);
    in[0] = -128;
    conv_neon(&op, in, out);
    TQ_CHECK_EQ_INT("neon conv saturation basse", out[0], -128);
}

static void test_hand_rounding_ties_up(void)
{
    /* acc = 5 (centre tap 5 x 1), M = 0.25 (m0 2^30, shift 32): 1.25 -> 1. A
     * two-step SQRDMULH + rounding shift would give 2, which is the bug the
     * single rounding avoids. acc = 6 -> 1.5 -> 2 (tie rounds up), acc = -6 ->
     * -1.5 -> -1 (up, i.e. towards +infinity). */
    int8_t w[9] = {0};
    w[4] = 1;
    const int32_t bias[1] = {0}, m0[1] = {ONE_M0}, sh[1] = {32};
    const tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, 0, 0);
    const int8_t values[3] = {5, 6, -6};
    const int8_t expected[3] = {1, 2, -1};
    for (int i = 0; i < 3; ++i) {
        int8_t out[1] = {0};
        conv_neon(&op, &values[i], out);
        TQ_CHECK_EQ_INT("neon arrondi unique", out[0], expected[i]);
    }
}

static void test_hand_pack_layout(void)
{
    /* Cin = 1, Cout = 1, weights 1..9. K = 9 -> Kp = 16, one block of 16
     * channels. Header (512 bytes) for channel 0: bias at 0, m0 at 64,
     * -(shift - 31) at 128, the "all shifts >= 32" flag at 192, 2^(shift-1)
     * at 256, -shift at 384. Then w[k4][v][i][kk]; channel 0 is v = 0, i = 0,
     * so its k values 4*k4 + kk sit at byte 64*k4 + kk: [1 2 3 4] at 0,
     * [5 6 7 8] at 64, [9 0 0 0] at 128. Channels 1..15 do not exist and must
     * be all zeros. */
    const int8_t w[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int32_t bias[1] = {-7}, m0[1] = {ONE_M0 + 3}, sh[1] = {33};
    tq_op op = conv_op(w, bias, m0, sh, 1, 1, 1, 1, 0, 0);
    TQ_CHECK_EQ_INT("pack taille", tq_conv3x3_neon_packed_bytes(&op), 512 + 16 * 16);
    TQ_CHECK_EQ_INT("pack scratch", tq_conv3x3_neon_scratch_bytes(&op), 4 * 16);
    int8_t *p = (int8_t *)tq_alloc_aligned(tq_conv3x3_neon_packed_bytes(&op));
    if (p == NULL) {
        printf("ECHEC allocation de test\n");
        exit(1);
    }
    tq_conv3x3_neon_pack(&op, p);
    int32_t b0, m00, e0, fast;
    int64_t r0, s0;
    memcpy(&b0, p, 4);
    memcpy(&m00, p + 64, 4);
    memcpy(&e0, p + 128, 4);
    memcpy(&fast, p + 192, 4);
    memcpy(&r0, p + 256, 8);
    memcpy(&s0, p + 384, 8);
    TQ_CHECK_EQ_INT("pack biais", b0, -7);
    TQ_CHECK_EQ_INT("pack m0", m00, ONE_M0 + 3);
    TQ_CHECK_EQ_INT("pack -(shift - 31)", e0, -2);
    TQ_CHECK_EQ_INT("pack chemin rapide (shift 33)", fast, 1);
    TQ_CHECK_EQ_INT("pack arrondi 2^32", r0, 4294967296LL);
    TQ_CHECK_EQ_INT("pack -shift", s0, -33);
    const int8_t *wp = p + 512;
    const int8_t exp_k[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0};
    for (int k = 0; k < 12; ++k) {
        TQ_CHECK_EQ_INT("pack poids canal 0", wp[64 * (k / 4) + k % 4], exp_k[k]);
    }
    int nonzero_elsewhere = 0;
    for (int byte = 0; byte < 256; ++byte) {
        if (byte % 64 >= 4 && wp[byte] != 0) {
            ++nonzero_elsewhere;
        }
    }
    TQ_CHECK_EQ_INT("pack canaux inexistants a zero", nonzero_elsewhere, 0);

    /* A shift of 31 rules out the fast path for the whole block. */
    const int32_t sh31[1] = {31};
    op.shift_pc = sh31;
    tq_conv3x3_neon_pack(&op, p);
    memcpy(&fast, p + 192, 4);
    TQ_CHECK_EQ_INT("pack chemin 64 bits (shift 31)", fast, 0);
    tq_free_aligned(p);
}

static void test_hand_relu_requant(void)
{
    /* Same values as test_kernels.c ([-5, 9, 20], zp_in 9, M = 0.5, zp_out -128
     * -> [-128, -128, -122]), repeated to fill one 16-lane vector plus a
     * 3-element scalar tail. */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 1;
    op.in_c = op.out_c = 19;
    op.zp_in = 9;
    op.zp_out = -128;
    op.m0 = HALF_M0;
    op.shift = 31;
    int8_t in[19], out[19], lut[TQ_RELU_LUT_BYTES];
    const int8_t pattern[3] = {-5, 9, 20}, expected[3] = {-128, -128, -122};
    for (int i = 0; i < 19; ++i) {
        in[i] = pattern[i % 3];
    }
    tq_relu_requant_neon_build_lut(&op, lut);
    /* Entry i is the output for input i - 128: -128 (entry 0) and 9 (entry 137)
     * give ReLU(<= 0) -> 0 -> -128; 20 (entry 148) gives -122; 127 (entry 255):
     * (127 - 9) * 0.5 = 59 -> -69. */
    TQ_CHECK_EQ_INT("table relu [0]", lut[0], -128);
    TQ_CHECK_EQ_INT("table relu [137]", lut[137], -128);
    TQ_CHECK_EQ_INT("table relu [148]", lut[148], -122);
    TQ_CHECK_EQ_INT("table relu [255]", lut[255], -69);
    tq_relu_requant_neon(&op, lut, in, out);
    for (int i = 0; i < 19; ++i) {
        TQ_CHECK_EQ_INT("neon relu requant", out[i], expected[i % 3]);
    }
}

static void test_hand_relu_all_inputs(void)
{
    /* All 256 int8 inputs in one buffer, so the TBL lookup goes through each of
     * its four 64-byte quarters. zp_in -1, M = 1 (m0 2^30, shift 30), zp_out
     * -100: output = clamp(max(x + 1, 0) - 100) = -100 for x <= -1, x - 99
     * above, saturating at 127 from x = 226 on, which int8 never reaches. */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 1;
    op.in_c = op.out_c = 256;
    op.zp_in = -1;
    op.zp_out = -100;
    op.m0 = ONE_M0;
    op.shift = 30;
    int8_t in[256], out[256], lut[TQ_RELU_LUT_BYTES];
    for (int i = 0; i < 256; ++i) {
        in[i] = (int8_t)(i - 128);
    }
    tq_relu_requant_neon_build_lut(&op, lut);
    tq_relu_requant_neon(&op, lut, in, out);
    int bad = 0;
    for (int i = 0; i < 256; ++i) {
        const int x = i - 128;
        const int expected = x <= -1 ? -100 : x - 99;
        if (out[i] != expected) {
            if (bad == 0) {
                TQ_CHECK_EQ_INT("neon relu 256 entrees", out[i], expected);
            }
            ++bad;
        }
    }
    TQ_CHECK_EQ_INT("neon relu 256 entrees ecarts", bad, 0);
}

static void test_hand_maxpool(void)
{
    /* 2x2 input, 16 channels. Channel ch holds ch, -ch, 3 and ch - 20 in its
     * four pixels, so its maximum is 3 for ch < 3 and ch otherwise. */
    tq_op op;
    memset(&op, 0, sizeof op);
    op.in_h = op.in_w = 2;
    op.out_h = op.out_w = 1;
    op.in_c = op.out_c = 16;
    int8_t in[4 * 16], out[16];
    for (int ch = 0; ch < 16; ++ch) {
        in[0 * 16 + ch] = (int8_t)ch;
        in[1 * 16 + ch] = (int8_t)-ch;
        in[2 * 16 + ch] = 3;
        in[3 * 16 + ch] = (int8_t)(ch - 20);
    }
    tq_maxpool2x2_neon(&op, in, out);
    for (int ch = 0; ch < 16; ++ch) {
        TQ_CHECK_EQ_INT("neon maxpool", out[ch], ch < 3 ? 3 : ch);
    }
}

/* ------------------------------------------------- NEON against scalar */

static void test_random_conv(int32_t min_shift)
{
    static const int hw[][2] = {{1, 1}, {1, 3}, {2, 2}, {3, 5}, {4, 4}, {5, 1}, {8, 8}};
    /* multiples of 16 take the implicit-GEMM path, the others im2col */
    static const int cins[] = {1, 2, 3, 4, 5, 8, 16, 17, 32, 48, 64};
    static const int couts[] = {1, 4, 15, 16, 17, 32, 48};
    int cases = 0, bad_cases = 0;

    for (size_t a = 0; a < sizeof hw / sizeof hw[0]; ++a) {
        for (size_t b = 0; b < sizeof cins / sizeof cins[0]; ++b) {
            for (size_t c = 0; c < sizeof couts / sizeof couts[0]; ++c) {
                const int h = hw[a][0], w = hw[a][1], cin = cins[b], cout = couts[c];
                const size_t n_in = (size_t)h * (size_t)w * (size_t)cin;
                const size_t n_out = (size_t)h * (size_t)w * (size_t)cout;
                const size_t n_w = (size_t)cout * 9u * (size_t)cin;
                int8_t *in = (int8_t *)malloc(n_in), *wt = (int8_t *)malloc(n_w);
                int8_t *ref = (int8_t *)malloc(n_out), *got = (int8_t *)malloc(n_out);
                int32_t *bias = (int32_t *)malloc(sizeof(int32_t) * (size_t)cout);
                int32_t *m0 = (int32_t *)malloc(sizeof(int32_t) * (size_t)cout);
                int32_t *sh = (int32_t *)malloc(sizeof(int32_t) * (size_t)cout);
                if (!in || !wt || !ref || !got || !bias || !m0 || !sh) {
                    printf("ECHEC allocation de test\n");
                    exit(1);
                }
                fill_int8(in, n_in);
                fill_int8(wt, n_w);
                for (int o = 0; o < cout; ++o) {
                    bias[o] = rng_range(-(1 << 20), 1 << 20);
                    m0[o] = random_m0();
                    sh[o] = random_shift_from(min_shift);
                }
                const tq_op op = conv_op(wt, bias, m0, sh, h, w, cin, cout, rng_range(-128, 127),
                                         rng_range(-128, 127));
                tq_conv3x3_scalar(&op, in, ref);
                memset(got, 0x5A, n_out);
                conv_neon(&op, in, got);
                ++cases;
                for (size_t i = 0; i < n_out; ++i) {
                    if (got[i] != ref[i]) {
                        ++bad_cases;
                        printf("conv %dx%d cin %d cout %d: premier ecart a l'octet %zu\n", h, w, cin, cout, i);
                        TQ_CHECK_EQ_INT("neon conv == scalaire", got[i], ref[i]);
                        break;
                    }
                }
                free(in);
                free(wt);
                free(ref);
                free(got);
                free(bias);
                free(m0);
                free(sh);
            }
        }
    }
    printf("conv aleatoire (shift >= %d): %d/%d formes identiques au scalaire\n", (int)min_shift,
           cases - bad_cases, cases);
    TQ_CHECK_EQ_INT("neon conv formes identiques", bad_cases, 0);
}

static void test_random_relu_requant(void)
{
    static const int sizes[] = {1, 15, 16, 17, 100, 4096};
    int bad = 0, total = 0;
    for (int rep = 0; rep < 20; ++rep) {
        for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; ++s) {
            const int n = sizes[s];
            int8_t *in = (int8_t *)malloc((size_t)n), *ref = (int8_t *)malloc((size_t)n);
            int8_t *got = (int8_t *)malloc((size_t)n);
            if (!in || !ref || !got) {
                printf("ECHEC allocation de test\n");
                exit(1);
            }
            fill_int8(in, (size_t)n);
            tq_op op;
            memset(&op, 0, sizeof op);
            op.in_h = op.in_w = 1;
            op.in_c = op.out_c = (uint16_t)n;
            op.zp_in = rng_range(-128, 127);
            op.zp_out = rng_range(-128, 127);
            op.m0 = random_m0();
            op.shift = random_shift();
            tq_relu_requant_scalar(&op, in, ref);
            int8_t lut[TQ_RELU_LUT_BYTES];
            tq_relu_requant_neon_build_lut(&op, lut);
            tq_relu_requant_neon(&op, lut, in, got);
            for (int i = 0; i < n; ++i, ++total) {
                if (got[i] != ref[i]) {
                    if (bad == 0) {
                        TQ_CHECK_EQ_INT("neon relu requant == scalaire", got[i], ref[i]);
                    }
                    ++bad;
                }
            }
            free(in);
            free(ref);
            free(got);
        }
    }
    printf("relu requant aleatoire: %d/%d valeurs identiques\n", total - bad, total);
    TQ_CHECK_EQ_INT("neon relu requant ecarts", bad, 0);
}

static void test_random_maxpool(void)
{
    static const int chans[] = {3, 16, 32, 48};
    int bad = 0, total = 0;
    for (size_t s = 0; s < sizeof chans / sizeof chans[0]; ++s) {
        const int c = chans[s], h = 6, w = 4;
        int8_t in[6 * 4 * 48], ref[3 * 2 * 48], got[3 * 2 * 48];
        fill_int8(in, (size_t)(h * w * c));
        tq_op op;
        memset(&op, 0, sizeof op);
        op.in_h = (uint16_t)h;
        op.in_w = (uint16_t)w;
        op.out_h = (uint16_t)(h / 2);
        op.out_w = (uint16_t)(w / 2);
        op.in_c = op.out_c = (uint16_t)c;
        tq_maxpool2x2_scalar(&op, in, ref);
        tq_maxpool2x2_neon(&op, in, got);
        for (int i = 0; i < (h / 2) * (w / 2) * c; ++i, ++total) {
            if (got[i] != ref[i]) {
                if (bad == 0) {
                    TQ_CHECK_EQ_INT("neon maxpool == scalaire", got[i], ref[i]);
                }
                ++bad;
            }
        }
    }
    printf("maxpool aleatoire: %d/%d valeurs identiques\n", total - bad, total);
    TQ_CHECK_EQ_INT("neon maxpool ecarts", bad, 0);
}

int main(void)
{
    test_hand_conv_padding_uses_zero_point();
    test_hand_conv_tap_order();
    test_hand_conv_two_channels();
    test_hand_conv_saturates();
    test_hand_rounding_ties_up();
    test_hand_pack_layout();
    test_hand_relu_requant();
    test_hand_relu_all_inputs();
    test_hand_maxpool();
    test_random_conv(1);  /* blocks with a shift below 32 take the 64-bit path */
    test_random_conv(32); /* every block on the fast path */
    test_random_relu_requant();
    test_random_maxpool();
    return tq_check_report("test_kernels_neon");
}
