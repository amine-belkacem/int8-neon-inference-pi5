#ifndef TQ_REQUANT_H
#define TQ_REQUANT_H

/*
 * Fixed-point requantization shared by every kernel (scalar now, NEON later):
 *
 *     rq(x) = floor((x * m0 + 2^(shift-1)) / 2^shift)
 *
 * i.e. x * m0 / 2^shift rounded once, ties towards +infinity. Same rule as
 * tinyq.quant.requantize in Python. m0 is in [2^30, 2^31) and shift in [1, 62],
 * both checked when the model is parsed, and |x| < 2^31, so the 64-bit sum
 * stays below 2^62 + 2^61 < 2^63.
 */

#include <stdint.h>

#define TQ_INT8_MIN (-128)
#define TQ_INT8_MAX 127

/*
 * Floor of v / 2^s. Right-shifting a negative signed value is
 * implementation-defined in C (gcc and clang do an arithmetic shift, but I do
 * not want the result to depend on that), so negatives go through the
 * identity floor(v / 2^s) = -(floor((-v - 1) / 2^s)) - 1.
 */
static inline int64_t tq_floor_shift(int64_t v, int s)
{
    if (v >= 0) {
        return v >> s;
    }
    return -((-(v + 1)) >> s) - 1;
}

static inline int64_t tq_requant(int32_t x, int32_t m0, int32_t shift)
{
    const int64_t product = (int64_t)x * (int64_t)m0 + ((int64_t)1 << (shift - 1));
    return tq_floor_shift(product, (int)shift);
}

static inline int8_t tq_sat8(int64_t v)
{
    if (v < TQ_INT8_MIN) {
        return (int8_t)TQ_INT8_MIN;
    }
    if (v > TQ_INT8_MAX) {
        return (int8_t)TQ_INT8_MAX;
    }
    return (int8_t)v;
}

#endif /* TQ_REQUANT_H */
