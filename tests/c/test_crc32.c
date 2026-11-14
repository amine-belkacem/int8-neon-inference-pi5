#include <string.h>

#include "tq/crc32.h"
#include "tq_check.h"

int main(void)
{
    /*
     * Empty input: the register starts at 0xFFFFFFFF, no byte is processed,
     * the final XOR with 0xFFFFFFFF gives 0x00000000.
     */
    TQ_CHECK_EQ_U32("crc32 vide", tq_crc32(NULL, 0), 0x00000000u);

    /*
     * "123456789" is the standard check string of the CRC catalogue
     * (Williams, "A painless guide to CRC error detection algorithms"; the
     * reveng catalogue lists CRC-32/ISO-HDLC with check=0xCBF43926).
     * tests/python/test_crc_cross.py checks the same value against zlib.crc32.
     */
    const char *check = "123456789";
    TQ_CHECK_EQ_U32("crc32 123456789", tq_crc32(check, strlen(check)), 0xCBF43926u);

    /*
     * Single zero byte, worked out by hand:
     * reg = 0xFFFFFFFF ^ 0x00 = 0xFFFFFFFF. Eight steps of
     * "shift right, XOR 0xEDB88320 if the bit shifted out was 1" are the same
     * as one table step: reg = table[reg & 0xFF] ^ (reg >> 8).
     * table[0xFF] (the last entry of the usual zlib table) is 0x2D02EF8D, and
     * reg >> 8 = 0x00FFFFFF, so reg = 0x2D02EF8D ^ 0x00FFFFFF = 0x2DFD1072.
     * Final XOR: 0x2DFD1072 ^ 0xFFFFFFFF = 0xD202EF8D.
     */
    const uint8_t zero = 0;
    TQ_CHECK_EQ_U32("crc32 octet 0x00", tq_crc32(&zero, 1), 0xD202EF8Du);

    /* Streaming in two chunks must give the one-shot value. */
    uint32_t crc = tq_crc32_update(0u, check, 4);
    crc = tq_crc32_update(crc, check + 4, strlen(check) - 4);
    TQ_CHECK_EQ_U32("crc32 en deux morceaux", crc, 0xCBF43926u);

    /* One flipped bit must change the CRC (CRC-32 detects all 1-bit errors). */
    char corrupted[10];
    memcpy(corrupted, check, sizeof corrupted);
    corrupted[4] ^= 0x01;
    TQ_CHECK_EQ_INT("crc32 detecte un bit inverse",
                    tq_crc32(corrupted, strlen(corrupted)) != 0xCBF43926u, 1);

    return tq_check_report("test_crc32");
}
