#ifndef TQ_CRC32_H
#define TQ_CRC32_H

/*
 * CRC-32 as used by zlib, PNG and Ethernet (reflected polynomial 0xEDB88320,
 * initial value and final XOR 0xFFFFFFFF).
 *
 * The model blob ends with this checksum. I picked the zlib variant on purpose:
 * the Python side writing the blob gets the same value from zlib.crc32() without
 * any extra dependency, and the test suite checks the two against each other.
 */

#include <stddef.h>
#include <stdint.h>

/* CRC of a whole buffer. data may be NULL only when len is 0. */
uint32_t tq_crc32(const void *data, size_t len);

/*
 * Streaming form: start with crc = 0 and feed the chunks in order.
 * tq_crc32_update(tq_crc32_update(0, a, n), b, m) == tq_crc32(a || b).
 */
uint32_t tq_crc32_update(uint32_t crc, const void *data, size_t len);

#endif /* TQ_CRC32_H */
