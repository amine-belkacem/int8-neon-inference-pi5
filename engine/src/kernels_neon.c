/*
 * NEON + SDOT kernels for the Cortex-A76 (Armv8.2-A dot product extension).
 *
 * The convolution is an im2col + GEMM done four output pixels at a time:
 *
 *   - im2col: for 4 neighbouring output pixels, copy the 3x3 x Cin input
 *     values each one needs into a row of K = 9 x Cin bytes (padded taps get
 *     zp_in, exactly as in the scalar kernel), zero-padded to Kp, a multiple
 *     of 16. The k index is (ky * 3 + kx) * Cin + ci, the same order as the
 *     [Cout][3][3][Cin] weights, so a weight row needs no reshuffling.
 *   - micro-kernel: 4 pixels x 16 output channels, 16 int32x4 accumulators.
 *     One SDOT-by-lane multiplies 4 output channels x 4 k values of the
 *     weights by 4 k values of one pixel, broadcast from a lane:
 *         acc[pixel][oc4] += w[oc4][k4] . x[pixel][k4]
 *     Per 16 k values: 4 input loads, 16 weight loads, 64 SDOT.
 *   - requantization in NEON with the same single rounding as the reference:
 *     64-bit product plus 2^(s-1) (SMLAL), arithmetic shift right by s
 *     (SSHL by -s, which floors), then saturating narrowings.
 *
 * Weights are re-laid out once, at engine init, so the micro-kernel reads
 * them strictly sequentially. Each block of 16 output channels holds:
 *     int32 bias[16], int32 m0[16], int64 round[16], int64 neg_shift[16],
 *     int8  w[Kp/4][4 oc-vectors][4 oc][4 k]
 * Output channels beyond Cout (if Cout is not a multiple of 16) get zero
 * weights and harmless requantization constants, and are never stored.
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
#define HEADER_BYTES (OC_BLOCK * (4 + 4 + 8 + 8))

static size_t round_up(size_t n, size_t m)
{
    return (n + m - 1) / m * m;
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
    return PIX_BLOCK * padded_k(op);
}

void tq_conv3x3_neon_pack(const tq_op *op, int8_t *packed)
{
    const size_t k = (size_t)9 * op->in_c;
    const size_t kp = padded_k(op);
    const size_t cout = op->out_c;

    for (size_t b = 0; b < n_blocks(op); ++b) {
        int8_t *blk = packed + b * block_bytes(op);
        int32_t *bias = (int32_t *)(void *)blk;
        int32_t *m0 = bias + OC_BLOCK;
        int64_t *rnd = (int64_t *)(void *)(m0 + OC_BLOCK);
        int64_t *nsh = rnd + OC_BLOCK;
        int8_t *w = blk + HEADER_BYTES;

        for (size_t j = 0; j < OC_BLOCK; ++j) {
            const size_t oc = b * OC_BLOCK + j;
            const int real = oc < cout;
            const int32_t shift = real ? op->shift_pc[oc] : 30;
            bias[j] = real ? op->bias[oc] : 0;
            m0[j] = real ? op->m0_pc[oc] : (int32_t)1 << 30;
            rnd[j] = (int64_t)1 << (shift - 1);
            nsh[j] = -(int64_t)shift;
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

/* im2col row of output pixel p: K values in weight order, then zeros up to kp. */
static void im2col_row(const tq_op *op, const int8_t *in, size_t p, int8_t *row, size_t kp)
{
    const int h = op->in_h;
    const int w = op->in_w;
    const size_t cin = op->in_c;
    const int oy = (int)(p / (size_t)w);
    const int ox = (int)(p % (size_t)w);
    const int8_t pad = (int8_t)op->zp_in; /* zp_in is checked to fit int8 by the parser */
    int8_t *dst = row;

    for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy + ky - 1;
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = ox + kx - 1;
            if (iy < 0 || iy >= h || ix < 0 || ix >= w) {
                memset(dst, pad, cin);
            } else {
                memcpy(dst, in + ((size_t)iy * (size_t)w + (size_t)ix) * cin, cin);
            }
            dst += cin;
        }
    }
    memset(dst, 0, kp - (size_t)(dst - row));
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

typedef struct {
    int32x4_t m0[4];
    int64x2_t rnd[8];
    int64x2_t nsh[8];
} rq_consts;

static inline int8x16_t requant16(const rq_consts *c, int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3,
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

void tq_conv3x3_neon(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out)
{
    const size_t kp = padded_k(op);
    const size_t cout = op->out_c;
    const size_t npix = (size_t)op->out_h * op->out_w;
    const size_t nb = n_blocks(op);
    const size_t bbytes = block_bytes(op);
    const int32x4_t zp_out = vdupq_n_s32(op->zp_out);

    for (size_t p0 = 0; p0 < npix; p0 += PIX_BLOCK) {
        const size_t np = npix - p0 < PIX_BLOCK ? npix - p0 : PIX_BLOCK;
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
            const int8_t *blk = packed + b * bbytes;
            const int32_t *bias = (const int32_t *)(const void *)blk;
            const int32_t *m0 = bias + OC_BLOCK;
            const int64_t *rnd = (const int64_t *)(const void *)(m0 + OC_BLOCK);
            const int64_t *nsh = rnd + OC_BLOCK;
            const int8_t *wq = blk + HEADER_BYTES;

            const int32x4_t b0 = vld1q_s32(bias), b1 = vld1q_s32(bias + 4);
            const int32x4_t b2 = vld1q_s32(bias + 8), b3 = vld1q_s32(bias + 12);
            int32x4_t a00 = b0, a01 = b1, a02 = b2, a03 = b3;
            int32x4_t a10 = b0, a11 = b1, a12 = b2, a13 = b3;
            int32x4_t a20 = b0, a21 = b1, a22 = b2, a23 = b3;
            int32x4_t a30 = b0, a31 = b1, a32 = b2, a33 = b3;

            for (size_t k = 0; k < kp; k += 16, wq += 256) {
                const int8x16_t x0 = vld1q_s8(row0 + k);
                const int8x16_t x1 = vld1q_s8(row1 + k);
                const int8x16_t x2 = vld1q_s8(row2 + k);
                const int8x16_t x3 = vld1q_s8(row3 + k);
                SDOT_STEP(0);
                SDOT_STEP(1);
                SDOT_STEP(2);
                SDOT_STEP(3);
            }

            rq_consts c;
            for (int v = 0; v < 4; ++v) {
                c.m0[v] = vld1q_s32(m0 + 4 * v);
            }
            for (int v = 0; v < 8; ++v) {
                c.rnd[v] = vld1q_s64(rnd + 2 * v);
                c.nsh[v] = vld1q_s64(nsh + 2 * v);
            }
            const size_t oc0 = b * OC_BLOCK;
            const size_t n_oc = cout - oc0;
            int8_t *dst = out + p0 * cout + oc0;
            store16(dst, requant16(&c, a00, a01, a02, a03, zp_out), n_oc);
            if (np > 1) {
                store16(dst + cout, requant16(&c, a10, a11, a12, a13, zp_out), n_oc);
            }
            if (np > 2) {
                store16(dst + 2 * cout, requant16(&c, a20, a21, a22, a23, zp_out), n_oc);
            }
            if (np > 3) {
                store16(dst + 3 * cout, requant16(&c, a30, a31, a32, a33, zp_out), n_oc);
            }
        }
    }
}

void tq_relu_requant_neon(const tq_op *op, const int8_t *in, int8_t *out)
{
    const size_t n = (size_t)op->in_h * op->in_w * op->in_c;
    const int16x8_t zp_in = vdupq_n_s16((int16_t)op->zp_in);
    const int16x8_t zero = vdupq_n_s16(0);
    const int32x4_t zp_out = vdupq_n_s32(op->zp_out);
    const int32x4_t m0 = vdupq_n_s32(op->m0);
    const int64x2_t rnd = vdupq_n_s64((int64_t)1 << (op->shift - 1));
    const int64x2_t nsh = vdupq_n_s64(-(int64_t)op->shift);
    size_t i = 0;

    for (; i + 16 <= n; i += 16) {
        const int8x16_t x = vld1q_s8(in + i);
        /* x - zp_in is in [-255, 255]: int16 holds it; ReLU, then widen to int32. */
        const int16x8_t lo = vmaxq_s16(vsubq_s16(vmovl_s8(vget_low_s8(x)), zp_in), zero);
        const int16x8_t hi = vmaxq_s16(vsubq_s16(vmovl_high_s8(x), zp_in), zero);
        const int32x4_t r0 = requant4(vmovl_s16(vget_low_s16(lo)), m0, rnd, rnd, nsh, nsh);
        const int32x4_t r1 = requant4(vmovl_high_s16(lo), m0, rnd, rnd, nsh, nsh);
        const int32x4_t r2 = requant4(vmovl_s16(vget_low_s16(hi)), m0, rnd, rnd, nsh, nsh);
        const int32x4_t r3 = requant4(vmovl_high_s16(hi), m0, rnd, rnd, nsh, nsh);
        vst1q_s8(out + i, narrow16(r0, r1, r2, r3, zp_out));
    }
    for (; i < n; ++i) {
        int32_t d = (int32_t)in[i] - op->zp_in;
        if (d < 0) {
            d = 0;
        }
        out[i] = tq_sat8(tq_requant(d, op->m0, op->shift) + op->zp_out);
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
