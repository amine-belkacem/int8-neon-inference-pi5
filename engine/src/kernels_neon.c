/*
 * NEON + SDOT kernels for the Cortex-A76 (Armv8.2-A dot product extension).
 *
 * The convolution is a GEMM done four output pixels at a time:
 *
 *   - the k index is (ky * 3 + kx) * Cin + ci, the order of the
 *     [Cout][3][3][Cin] weights, so a weight row needs no reshuffling.
 *   - micro-kernel: 4 pixels x 16 output channels, 16 int32x4 accumulators.
 *     One SDOT-by-lane multiplies 4 output channels x 4 k values of the
 *     weights by 4 k values of one pixel, broadcast from a lane:
 *         acc[pixel][oc4] += w[oc4][k4] . x[pixel][k4]
 *     Per 16 k values: 4 input loads, 16 weight loads, 64 SDOT.
 *   - where the input bytes come from:
 *       Cin a multiple of 16 (every layer but the first): implicit GEMM. For
 *       each of the 9 taps, each pixel gets a pointer straight into the
 *       input tensor (NHWC, so Cin contiguous bytes), or into a row of zp_in
 *       when the tap falls outside the image. Nothing is copied.
 *       Other Cin (the first layer, Cin = 3): im2col. The 4 pixels' 9 x Cin
 *       values are copied into rows zero-padded to Kp, a multiple of 16. For
 *       an interior pixel, the 3 taps of one kernel row are 3 x Cin
 *       contiguous bytes, copied in one go.
 *   - requantization in NEON with the same single rounding as the reference.
 *     When every shift of a block is >= 32 (all of them in this model), two
 *     32-bit instructions per 4 outputs: SQDMULH then a rounding shift
 *     (SRSHL); requant4_fast explains why that is exact. Otherwise the 64-bit
 *     way: product plus 2^(s-1) (SMLAL), arithmetic shift right by s (SSHL by
 *     -s, which floors). Then saturating narrowings.
 *
 * Weights are re-laid out once, at engine init, so the micro-kernel reads
 * them strictly sequentially. Each block of 16 output channels holds a
 * 512-byte header (biases and requantization constants, layout below), then
 *     int8  w[Kp/4][4 oc-vectors][4 oc][4 k]
 * Output channels beyond Cout (if Cout is not a multiple of 16) get zero
 * weights and harmless requantization constants, and are never stored.
 *
 * ReLU-requant has only 256 possible inputs, so it is a 256-byte table built
 * at init with the scalar tq_requant (bit-exact by construction) and applied
 * with TBL, 16 bytes per lookup.
 */

#include "tq/kernels.h"

#include <string.h>

#include "tq/requant.h"

#if !defined(__aarch64__) || !defined(__ARM_FEATURE_DOTPROD)
#error "kernels_neon.c needs AArch64 with the dot product extension (e.g. -mcpu=cortex-a76)"
#endif

#include <arm_neon.h>

#define OC_BLOCK 16
#define PIX_BLOCK 4
/*
 * Block header, 512 bytes:
 *   0  int32 bias[16]      zero-point term folded in
 *  64  int32 m0[16]
 * 128  int32 neg_e[16]     -(shift - 31), used by the fast requantization
 * 192  int32 fast          1 if every shift of the block is >= 32 (then 60 bytes of padding)
 * 256  int64 round[16]     2^(shift - 1), used by the 64-bit requantization
 * 384  int64 neg_shift[16]
 */
#define HEADER_BYTES 512
#define OFF_M0 64
#define OFF_NEG_E 128
#define OFF_FAST 192
#define OFF_ROUND 256
#define OFF_NEG_SHIFT 384
#define FAST_MIN_SHIFT 32

static size_t round_up(size_t n, size_t m)
{
    return (n + m - 1) / m * m;
}

static int implicit_gemm(const tq_op *op)
{
    return op->in_c % 16 == 0;
}

static size_t padded_k(const tq_op *op)
{
    return round_up((size_t)9 * op->in_c, 16);
}

static size_t block_bytes(const tq_op *op)
{
    return HEADER_BYTES + padded_k(op) * OC_BLOCK;
}

static size_t n_blocks(const tq_op *op)
{
    return round_up(op->out_c, OC_BLOCK) / OC_BLOCK;
}

size_t tq_conv3x3_neon_packed_bytes(const tq_op *op)
{
    return n_blocks(op) * block_bytes(op);
}

size_t tq_conv3x3_neon_scratch_bytes(const tq_op *op)
{
    /* implicit GEMM: one row of zp_in for the padding taps; im2col: 4 rows */
    return implicit_gemm(op) ? op->in_c : PIX_BLOCK * padded_k(op);
}

void tq_conv3x3_neon_pack(const tq_op *op, int8_t *packed)
{
    const size_t k = (size_t)9 * op->in_c;
    const size_t kp = padded_k(op);
    const size_t cout = op->out_c;

    for (size_t b = 0; b < n_blocks(op); ++b) {
        int8_t *blk = packed + b * block_bytes(op);
        int32_t *bias = (int32_t *)(void *)blk;
        int32_t *m0 = (int32_t *)(void *)(blk + OFF_M0);
        int32_t *neg_e = (int32_t *)(void *)(blk + OFF_NEG_E);
        int32_t *fast = (int32_t *)(void *)(blk + OFF_FAST);
        int64_t *rnd = (int64_t *)(void *)(blk + OFF_ROUND);
        int64_t *nsh = (int64_t *)(void *)(blk + OFF_NEG_SHIFT);
        int8_t *w = blk + HEADER_BYTES;

        memset(blk, 0, HEADER_BYTES);
        fast[0] = 1;
        for (size_t j = 0; j < OC_BLOCK; ++j) {
            const size_t oc = b * OC_BLOCK + j;
            const int real = oc < cout;
            /* channels that do not exist: zero weights and bias, any valid multiplier */
            const int32_t shift = real ? op->shift_pc[oc] : FAST_MIN_SHIFT;
            bias[j] = real ? op->bias[oc] : 0;
            m0[j] = real ? op->m0_pc[oc] : (int32_t)1 << 30;
            neg_e[j] = -(shift - 31);
            rnd[j] = (int64_t)1 << (shift - 1);
            nsh[j] = -(int64_t)shift;
            if (shift < FAST_MIN_SHIFT) {
                fast[0] = 0;
            }
        }
        /* w[k4][v][i][kk] = weight of output channel b*16 + 4v + i at k = 4*k4 + kk */
        for (size_t k4 = 0; k4 < kp / 4; ++k4) {
            for (size_t v = 0; v < 4; ++v) {
                for (size_t i = 0; i < 4; ++i) {
                    const size_t oc = b * OC_BLOCK + 4 * v + i;
                    for (size_t kk = 0; kk < 4; ++kk) {
                        const size_t kidx = 4 * k4 + kk;
                        int8_t value = 0;
                        if (oc < cout && kidx < k) {
                            value = op->weights[oc * k + kidx];
                        }
                        w[((k4 * 4 + v) * 4 + i) * 4 + kk] = value;
                    }
                }
            }
        }
    }
}

/*
 * Small copies and fills in fixed-size pieces: the compiler inlines a memcpy or
 * memset whose size is a constant, while a variable size (9 bytes for the
 * first layer) becomes a library call that costs more than the copy itself.
 */
static inline void copy_small(int8_t *d, const int8_t *s, size_t n)
{
    for (; n >= 8; n -= 8, d += 8, s += 8) {
        memcpy(d, s, 8);
    }
    if (n & 4) {
        memcpy(d, s, 4);
        d += 4;
        s += 4;
    }
    if (n & 2) {
        memcpy(d, s, 2);
        d += 2;
        s += 2;
    }
    if (n & 1) {
        *d = *s;
    }
}

static inline void fill_small(int8_t *d, int8_t v, size_t n)
{
    const int8x8_t vv = vdup_n_s8(v);
    for (; n >= 8; n -= 8, d += 8) {
        vst1_s8(d, vv);
    }
    for (; n > 0; --n, ++d) {
        *d = v;
    }
}

/* im2col row of output pixel p: K values in weight order, then zeros up to kp. */
static void im2col_row(const tq_op *op, const int8_t *in, size_t p, int8_t *row, size_t kp)
{
    const int h = op->in_h;
    const int w = op->in_w;
    const size_t cin = op->in_c;
    const int oy = (int)(p / (size_t)w);
    const int ox = (int)(p % (size_t)w);
    const int8_t pad = (int8_t)op->zp_in; /* zp_in is checked to fit int8 by the parser */
    const int x_inside = ox >= 1 && ox + 1 < w;
    int8_t *dst = row;

    for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy + ky - 1;
        if (iy < 0 || iy >= h) {
            fill_small(dst, pad, 3 * cin);
        } else if (x_inside) {
            /* the three taps of this kernel row are adjacent pixels: 3 x Cin contiguous bytes */
            copy_small(dst, in + ((size_t)iy * (size_t)w + (size_t)(ox - 1)) * cin, 3 * cin);
        } else {
            for (int kx = 0; kx < 3; ++kx) {
                const int ix = ox + kx - 1;
                if (ix < 0 || ix >= w) {
                    fill_small(dst + (size_t)kx * cin, pad, cin);
                } else {
                    copy_small(dst + (size_t)kx * cin, in + ((size_t)iy * (size_t)w + (size_t)ix) * cin, cin);
                }
            }
        }
        dst += 3 * cin;
    }
    fill_small(dst, 0, kp - (size_t)(dst - row));
}

/* x * m0 / 2^s rounded once, for 4 int32 lanes, clipped to int32. */
static inline int32x4_t requant4(int32x4_t acc, int32x4_t m0, int64x2_t rnd_lo, int64x2_t rnd_hi,
                                 int64x2_t nsh_lo, int64x2_t nsh_hi)
{
    int64x2_t lo = vmlal_s32(rnd_lo, vget_low_s32(acc), vget_low_s32(m0));
    int64x2_t hi = vmlal_high_s32(rnd_hi, acc, m0);
    lo = vshlq_s64(lo, nsh_lo); /* negative count: arithmetic shift right, i.e. floor */
    hi = vshlq_s64(hi, nsh_hi);
    return vcombine_s32(vqmovn_s64(lo), vqmovn_s64(hi));
}

/*
 * Add zp_out and saturate 16 int32 to int8. Clipping to int32 first (requant4)
 * and then to int16 and int8 gives the same result as tq_sat8(x + zp_out):
 * a value clipped at the int32 bound is far outside int8 either way.
 */
static inline int8x16_t narrow16(int32x4_t r0, int32x4_t r1, int32x4_t r2, int32x4_t r3, int32x4_t zp)
{
    const int16x8_t h0 = vcombine_s16(vqmovn_s32(vqaddq_s32(r0, zp)), vqmovn_s32(vqaddq_s32(r1, zp)));
    const int16x8_t h1 = vcombine_s16(vqmovn_s32(vqaddq_s32(r2, zp)), vqmovn_s32(vqaddq_s32(r3, zp)));
    return vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
}

/*
 * The same value in two 32-bit instructions, valid when shift >= 32. With
 * P = x * m0 and e = shift - 31 >= 1:
 *   SQDMULH gives hi = floor(2P / 2^32) = floor(P / 2^31), so P = hi * 2^31 + lo
 *   with 0 <= lo < 2^31 (it cannot saturate: m0 >= 2^30 > 0), and
 *   floor((P + 2^(shift-1)) / 2^shift) = floor((hi + 2^(e-1) + lo / 2^31) / 2^e)
 *                                      = floor((hi + 2^(e-1)) / 2^e)
 *   because hi + 2^(e-1) is an integer and lo / 2^31 < 1 cannot carry it past
 *   the next multiple of 2^e. That is SRSHL by -e: add 2^(e-1), shift right
 *   arithmetically. One rounding, ties up, as in the reference. (SQRDMULH
 *   would round a first time at bit 31, which is the double rounding the
 *   reference avoids.)
 */
static inline int32x4_t requant4_fast(int32x4_t acc, int32x4_t m0, int32x4_t neg_e)
{
    return vrshlq_s32(vqdmulhq_s32(acc, m0), neg_e);
}

/* Constants of one block for each requantization path, always loaded whole. */
typedef struct {
    int32x4_t m0[4];
    int32x4_t neg_e[4];
} rq_fast;

typedef struct {
    int32x4_t m0[4];
    int64x2_t rnd[8];
    int64x2_t nsh[8];
} rq_wide;

static inline int block_is_fast(const int8_t *blk)
{
    return *(const int32_t *)(const void *)(blk + OFF_FAST) != 0;
}

static inline rq_fast load_rq_fast(const int8_t *blk)
{
    const int32_t *m0 = (const int32_t *)(const void *)(blk + OFF_M0);
    const int32_t *neg_e = (const int32_t *)(const void *)(blk + OFF_NEG_E);
    rq_fast c;
    for (int v = 0; v < 4; ++v) {
        c.m0[v] = vld1q_s32(m0 + 4 * v);
        c.neg_e[v] = vld1q_s32(neg_e + 4 * v);
    }
    return c;
}

static inline rq_wide load_rq_wide(const int8_t *blk)
{
    const int32_t *m0 = (const int32_t *)(const void *)(blk + OFF_M0);
    const int64_t *rnd = (const int64_t *)(const void *)(blk + OFF_ROUND);
    const int64_t *nsh = (const int64_t *)(const void *)(blk + OFF_NEG_SHIFT);
    rq_wide c;
    for (int v = 0; v < 4; ++v) {
        c.m0[v] = vld1q_s32(m0 + 4 * v);
    }
    for (int v = 0; v < 8; ++v) {
        c.rnd[v] = vld1q_s64(rnd + 2 * v);
        c.nsh[v] = vld1q_s64(nsh + 2 * v);
    }
    return c;
}

static inline int8x16_t requant16_fast(const rq_fast *c, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3,
                                       int32x4_t zp)
{
    return narrow16(requant4_fast(a0, c->m0[0], c->neg_e[0]), requant4_fast(a1, c->m0[1], c->neg_e[1]),
                    requant4_fast(a2, c->m0[2], c->neg_e[2]), requant4_fast(a3, c->m0[3], c->neg_e[3]), zp);
}

static inline int8x16_t requant16_wide(const rq_wide *c, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3,
                                       int32x4_t zp)
{
    return narrow16(requant4(a0, c->m0[0], c->rnd[0], c->rnd[1], c->nsh[0], c->nsh[1]),
                    requant4(a1, c->m0[1], c->rnd[2], c->rnd[3], c->nsh[2], c->nsh[3]),
                    requant4(a2, c->m0[2], c->rnd[4], c->rnd[5], c->nsh[4], c->nsh[5]),
                    requant4(a3, c->m0[3], c->rnd[6], c->rnd[7], c->nsh[6], c->nsh[7]), zp);
}

static inline void store16(int8_t *dst, int8x16_t v, size_t n)
{
    if (n >= OC_BLOCK) {
        vst1q_s8(dst, v);
    } else {
        int8_t tmp[OC_BLOCK];
        vst1q_s8(tmp, v);
        memcpy(dst, tmp, n);
    }
}

/* One SDOT-by-lane step: 4 output-channel vectors x 4 pixels for k4 = lane L of the x registers. */
#define SDOT_STEP(L)                                                    \
    do {                                                                \
        const int8x16_t w0 = vld1q_s8(wq + 64 * (L));                   \
        const int8x16_t w1 = vld1q_s8(wq + 64 * (L) + 16);              \
        const int8x16_t w2 = vld1q_s8(wq + 64 * (L) + 32);              \
        const int8x16_t w3 = vld1q_s8(wq + 64 * (L) + 48);              \
        a00 = vdotq_laneq_s32(a00, w0, x0, L);                          \
        a01 = vdotq_laneq_s32(a01, w1, x0, L);                          \
        a02 = vdotq_laneq_s32(a02, w2, x0, L);                          \
        a03 = vdotq_laneq_s32(a03, w3, x0, L);                          \
        a10 = vdotq_laneq_s32(a10, w0, x1, L);                          \
        a11 = vdotq_laneq_s32(a11, w1, x1, L);                          \
        a12 = vdotq_laneq_s32(a12, w2, x1, L);                          \
        a13 = vdotq_laneq_s32(a13, w3, x1, L);                          \
        a20 = vdotq_laneq_s32(a20, w0, x2, L);                          \
        a21 = vdotq_laneq_s32(a21, w1, x2, L);                          \
        a22 = vdotq_laneq_s32(a22, w2, x2, L);                          \
        a23 = vdotq_laneq_s32(a23, w3, x2, L);                          \
        a30 = vdotq_laneq_s32(a30, w0, x3, L);                          \
        a31 = vdotq_laneq_s32(a31, w1, x3, L);                          \
        a32 = vdotq_laneq_s32(a32, w2, x3, L);                          \
        a33 = vdotq_laneq_s32(a33, w3, x3, L);                          \
    } while (0)

/* 16 k values for the 4 pixels whose next input bytes start at s0..s3; advances wq by 256. */
#define SDOT_16K(s0, s1, s2, s3)                                        \
    do {                                                                \
        const int8x16_t x0 = vld1q_s8(s0);                              \
        const int8x16_t x1 = vld1q_s8(s1);                              \
        const int8x16_t x2 = vld1q_s8(s2);                              \
        const int8x16_t x3 = vld1q_s8(s3);                              \
        SDOT_STEP(0);                                                   \
        SDOT_STEP(1);                                                   \
        SDOT_STEP(2);                                                   \
        SDOT_STEP(3);                                                   \
        wq += 256;                                                      \
    } while (0)

/*
 * Requantizes the 4 x 16 accumulators of one block and stores the pixels that
 * exist (np of them) and the channels that exist (n_oc, at most 16).
 */
#define STORE_PIXELS(KIND)                                                                  \
    do {                                                                                    \
        const rq_##KIND c = load_rq_##KIND(blk);                                            \
        store16(dst, requant16_##KIND(&c, a00, a01, a02, a03, zp_out), n_oc);               \
        if (np > 1) {                                                                       \
            store16(dst + cout, requant16_##KIND(&c, a10, a11, a12, a13, zp_out), n_oc);    \
        }                                                                                   \
        if (np > 2) {                                                                       \
            store16(dst + 2 * cout, requant16_##KIND(&c, a20, a21, a22, a23, zp_out), n_oc); \
        }                                                                                   \
        if (np > 3) {                                                                       \
            store16(dst + 3 * cout, requant16_##KIND(&c, a30, a31, a32, a33, zp_out), n_oc); \
        }                                                                                   \
    } while (0)

#define STORE_BLOCK()                                                   \
    do {                                                                \
        const size_t n_oc = cout - b * OC_BLOCK;                        \
        int8_t *dst = out + p0 * cout + b * OC_BLOCK;                   \
        if (block_is_fast(blk)) {                                       \
            STORE_PIXELS(fast);                                         \
        } else {                                                        \
            STORE_PIXELS(wide);                                         \
        }                                                               \
    } while (0)

/* Accumulators of one block, initialised with its 16 biases (zero-point term folded in). */
#define BLOCK_PROLOGUE()                                                \
    const int8_t *blk = packed + b * bbytes;                            \
    const int32_t *bias = (const int32_t *)(const void *)blk;           \
    const int8_t *wq = blk + HEADER_BYTES;                              \
    const int32x4_t b0 = vld1q_s32(bias), b1 = vld1q_s32(bias + 4);     \
    const int32x4_t b2 = vld1q_s32(bias + 8), b3 = vld1q_s32(bias + 12); \
    int32x4_t a00 = b0, a01 = b1, a02 = b2, a03 = b3;                   \
    int32x4_t a10 = b0, a11 = b1, a12 = b2, a13 = b3;                   \
    int32x4_t a20 = b0, a21 = b1, a22 = b2, a23 = b3;                   \
    int32x4_t a30 = b0, a31 = b1, a32 = b2, a33 = b3

static void conv_im2col(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out,
                        size_t p_begin, size_t p_end)
{
    const size_t kp = padded_k(op);
    const size_t cout = op->out_c;
    const size_t nb = n_blocks(op);
    const size_t bbytes = block_bytes(op);
    const int32x4_t zp_out = vdupq_n_s32(op->zp_out);

    for (size_t p0 = p_begin; p0 < p_end; p0 += PIX_BLOCK) {
        const size_t np = p_end - p0 < PIX_BLOCK ? p_end - p0 : PIX_BLOCK;
        for (size_t r = 0; r < PIX_BLOCK; ++r) {
            if (r < np) {
                im2col_row(op, in, p0 + r, scratch + r * kp, kp);
            } else {
                memset(scratch + r * kp, 0, kp); /* tail: computed, never stored */
            }
        }
        const int8_t *row0 = scratch;
        const int8_t *row1 = scratch + kp;
        const int8_t *row2 = scratch + 2 * kp;
        const int8_t *row3 = scratch + 3 * kp;

        for (size_t b = 0; b < nb; ++b) {
            BLOCK_PROLOGUE();
            for (size_t k = 0; k < kp; k += 16) {
                SDOT_16K(row0 + k, row1 + k, row2 + k, row3 + k);
            }
            STORE_BLOCK();
        }
    }
}

static void conv_implicit(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out,
                          size_t p_begin, size_t p_end)
{
    const int h = op->in_h;
    const int w = op->in_w;
    const size_t cin = op->in_c;
    const size_t cout = op->out_c;
    const size_t nb = n_blocks(op);
    const size_t bbytes = block_bytes(op);
    const int32x4_t zp_out = vdupq_n_s32(op->zp_out);
    const int8_t *pad = scratch;
    const int8_t *src[PIX_BLOCK][9];

    memset(scratch, (int8_t)op->zp_in, cin); /* what an outside tap reads: the code of the real 0 */

    for (size_t p0 = p_begin; p0 < p_end; p0 += PIX_BLOCK) {
        const size_t np = p_end - p0 < PIX_BLOCK ? p_end - p0 : PIX_BLOCK;
        for (size_t r = 0; r < PIX_BLOCK; ++r) {
            const size_t p = r < np ? p0 + r : p0; /* tail: any valid pixel, never stored */
            const int oy = (int)(p / (size_t)w);
            const int ox = (int)(p % (size_t)w);
            for (int t = 0; t < 9; ++t) {
                const int iy = oy + t / 3 - 1;
                const int ix = ox + t % 3 - 1;
                src[r][t] = (iy < 0 || iy >= h || ix < 0 || ix >= w)
                                ? pad
                                : in + ((size_t)iy * (size_t)w + (size_t)ix) * cin;
            }
        }

        for (size_t b = 0; b < nb; ++b) {
            BLOCK_PROLOGUE();
            for (int t = 0; t < 9; ++t) {
                const int8_t *s0 = src[0][t], *s1 = src[1][t], *s2 = src[2][t], *s3 = src[3][t];
                for (size_t ci = 0; ci < cin; ci += 16) {
                    SDOT_16K(s0 + ci, s1 + ci, s2 + ci, s3 + ci);
                }
            }
            STORE_BLOCK();
        }
    }
}

void tq_conv3x3_neon_range(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out,
                           size_t p_begin, size_t p_end)
{
    if (implicit_gemm(op)) {
        conv_implicit(op, packed, scratch, in, out, p_begin, p_end);
    } else {
        conv_im2col(op, packed, scratch, in, out, p_begin, p_end);
    }
}

void tq_conv3x3_neon(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out)
{
    tq_conv3x3_neon_range(op, packed, scratch, in, out, 0, (size_t)op->out_h * op->out_w);
}

void tq_relu_requant_neon_build_lut(const tq_op *op, int8_t lut[256])
{
    /* entry i is the output for the int8 input i - 128 */
    for (int i = 0; i < 256; ++i) {
        int32_t d = (i - 128) - op->zp_in;
        if (d < 0) {
            d = 0;
        }
        lut[i] = tq_sat8(tq_requant(d, op->m0, op->shift) + op->zp_out);
    }
}

void tq_relu_requant_neon(const tq_op *op, const int8_t *lut, const int8_t *in, int8_t *out)
{
    tq_relu_requant_neon_range(lut, in, out, 0, (size_t)op->in_h * op->in_w * op->in_c);
}

void tq_relu_requant_neon_range(const int8_t *lut, const int8_t *in, int8_t *out, size_t begin, size_t end)
{
    /* The 256-byte table in 4 quarters of 4 registers: TBL looks up 64 bytes at a time. */
    const int8x16x4_t t0 = vld1q_s8_x4(lut), t1 = vld1q_s8_x4(lut + 64);
    const int8x16x4_t t2 = vld1q_s8_x4(lut + 128), t3 = vld1q_s8_x4(lut + 192);
    const uint8x16_t flip = vdupq_n_u8(0x80), q64 = vdupq_n_u8(64);
    size_t i = begin;

    for (; i + 16 <= end; i += 16) {
        /* int8 x -> table index x + 128, the same as flipping the sign bit */
        const uint8x16_t idx = veorq_u8(vreinterpretq_u8_s8(vld1q_s8(in + i)), flip);
        /* Each TBX only replaces the lanes whose index (minus the quarter's start) is below 64. */
        int8x16_t r = vqtbl4q_s8(t0, idx);
        const uint8x16_t idx1 = vsubq_u8(idx, q64);
        const uint8x16_t idx2 = vsubq_u8(idx1, q64);
        r = vqtbx4q_s8(r, t1, idx1);
        r = vqtbx4q_s8(r, t2, idx2);
        r = vqtbx4q_s8(r, t3, vsubq_u8(idx2, q64));
        vst1q_s8(out + i, r);
    }
    for (; i < end; ++i) {
        out[i] = lut[(int)in[i] + 128];
    }
}

void tq_maxpool2x2_neon(const tq_op *op, const int8_t *in, int8_t *out)
{
    const size_t c = op->in_c;
    if (c % 16 != 0) {
        tq_maxpool2x2_scalar(op, in, out);
        return;
    }
    const size_t w = op->in_w;
    const size_t oh = op->out_h;
    const size_t ow = op->out_w;
    for (size_t oy = 0; oy < oh; ++oy) {
        for (size_t ox = 0; ox < ow; ++ox) {
            const int8_t *p00 = in + ((2 * oy) * w + 2 * ox) * c;
            const int8_t *p01 = p00 + c;
            const int8_t *p10 = p00 + w * c;
            const int8_t *p11 = p10 + c;
            int8_t *dst = out + (oy * ow + ox) * c;
            for (size_t ch = 0; ch < c; ch += 16) {
                const int8x16_t top = vmaxq_s8(vld1q_s8(p00 + ch), vld1q_s8(p01 + ch));
                const int8x16_t bottom = vmaxq_s8(vld1q_s8(p10 + ch), vld1q_s8(p11 + ch));
                vst1q_s8(dst + ch, vmaxq_s8(top, bottom));
            }
        }
    }
}
