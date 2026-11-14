#include "tq/crc32.h"

/*
 * Bitwise implementation, no lookup table. The blob is about 1.2 MB and is
 * checked once at load time, so the ~8 cycles per bit do not matter, and a
 * table would only add 1 KB of constants that I would also have to test.
 */

#define TQ_CRC32_POLY_REFLECTED 0xEDB88320u
#define TQ_CRC32_XOR_MASK 0xFFFFFFFFu

uint32_t tq_crc32_update(uint32_t crc, const void *data, size_t len)
{
    const uint8_t *bytes = (const uint8_t *)data;

    /* The stored value is post-XORed; undo it so chunks can be chained. */
    crc ^= TQ_CRC32_XOR_MASK;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit) {
            /* mask is all ones when the low bit is set, zero otherwise */
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (TQ_CRC32_POLY_REFLECTED & mask);
        }
    }
    return crc ^ TQ_CRC32_XOR_MASK;
}

uint32_t tq_crc32(const void *data, size_t len)
{
    return tq_crc32_update(0u, data, len);
}
