#ifndef TQ_KERNELS_H
#define TQ_KERNELS_H

/*
 * One function per op type. Each reads `in` and writes `out` (never the same
 * buffer), with the shapes stored in the op. They trust the op: the model
 * parser has already checked shapes, offsets and multipliers.
 *
 * The _scalar versions are the plain-C reference of the engine: no intrinsics,
 * one output at a time, loops in the most readable order. They are the
 * baseline the NEON versions are measured against.
 */

#include <stdint.h>

#include "tq/tinyq.h"

void tq_input_lut_scalar(const tq_op *op, const uint8_t *tile, int8_t *out);
void tq_conv3x3_scalar(const tq_op *op, const int8_t *in, int8_t *out);
void tq_relu_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out);
void tq_maxpool2x2_scalar(const tq_op *op, const int8_t *in, int8_t *out);
void tq_relu_gap_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out);
/* acc (Cout values) receives the int32 accumulators if not NULL. */
void tq_linear_scalar(const tq_op *op, const int8_t *in, int8_t *out, int32_t *acc);

#endif /* TQ_KERNELS_H */
