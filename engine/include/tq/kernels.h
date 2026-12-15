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

#include <stddef.h>
#include <stdint.h>

#include "tq/tinyq.h"

void tq_input_lut_scalar(const tq_op *op, const uint8_t *tile, int8_t *out);
void tq_conv3x3_scalar(const tq_op *op, const int8_t *in, int8_t *out);
void tq_relu_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out);
/* The same on part of the output only, so that threads can share a layer:
 * output pixels [p_begin, p_end) of a conv, elements [begin, end) of a ReLU-requant. */
void tq_conv3x3_scalar_range(const tq_op *op, const int8_t *in, int8_t *out, size_t p_begin, size_t p_end);
void tq_relu_requant_scalar_range(const tq_op *op, const int8_t *in, int8_t *out, size_t begin, size_t end);
void tq_maxpool2x2_scalar(const tq_op *op, const int8_t *in, int8_t *out);
void tq_relu_gap_requant_scalar(const tq_op *op, const int8_t *in, int8_t *out);
/* acc (Cout values) receives the int32 accumulators if not NULL. */
void tq_linear_scalar(const tq_op *op, const int8_t *in, int8_t *out, int32_t *acc);

#ifdef TQ_KERNELS_NEON
/*
 * NEON + SDOT kernels (engine/src/kernels_neon.c), built with TQ_KERNELS=neon.
 * Same results as the scalar ones, byte for byte: test_kernels_neon compares
 * them on hand-computed cases and on thousands of random shapes.
 *
 * The convolution reads its weights from a block written once by
 * tq_conv3x3_neon_pack (at engine init, inside the arena), and uses a scratch
 * buffer of tq_conv3x3_neon_scratch_bytes (padding row or im2col rows).
 * ReLU-requant reads a 256-byte table written once by
 * tq_relu_requant_neon_build_lut.
 */
#define TQ_RELU_LUT_BYTES 256
size_t tq_conv3x3_neon_packed_bytes(const tq_op *op);
size_t tq_conv3x3_neon_scratch_bytes(const tq_op *op);
void tq_conv3x3_neon_pack(const tq_op *op, int8_t *packed);
void tq_conv3x3_neon(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out);
void tq_relu_requant_neon_build_lut(const tq_op *op, int8_t lut[TQ_RELU_LUT_BYTES]);
void tq_relu_requant_neon(const tq_op *op, const int8_t *lut, const int8_t *in, int8_t *out);
/* Parts of the output, for threads: output pixels [p_begin, p_end) of a conv
 * (p_begin a multiple of 4), elements [begin, end) of a ReLU-requant. */
void tq_conv3x3_neon_range(const tq_op *op, const int8_t *packed, int8_t *scratch, const int8_t *in, int8_t *out,
                           size_t p_begin, size_t p_end);
void tq_relu_requant_neon_range(const int8_t *lut, const int8_t *in, int8_t *out, size_t begin, size_t end);
void tq_maxpool2x2_neon(const tq_op *op, const int8_t *in, int8_t *out);
#endif

#endif /* TQ_KERNELS_H */
