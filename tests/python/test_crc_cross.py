"""The C CRC-32 and Python's zlib.crc32 must agree on the test vectors.

The model blob is written by Python (zlib.crc32) and checked by the C loader
(tq_crc32). These are the expected values hard-coded in tests/c/test_crc32.c;
if zlib disagrees with any of them, the C test is checking the wrong thing.
"""

import zlib

import pytest

C_TEST_VECTORS = [
    ("vide", b"", 0x00000000),
    ("123456789", b"123456789", 0xCBF43926),
    ("octet 0x00", b"\x00", 0xD202EF8D),
]


@pytest.mark.parametrize("name, data, expected", C_TEST_VECTORS)
def test_zlib_matches_c_test_vectors(name, data, expected):
    got = zlib.crc32(data)
    assert got == expected, f"ECHEC crc32 {name}: obtenu=0x{got:08X} attendu=0x{expected:08X}"


def test_zlib_streaming_matches_c_convention():
    # Same chaining rule as tq_crc32_update(): start at 0, feed chunks in order.
    got = zlib.crc32(b"56789", zlib.crc32(b"1234"))
    assert got == 0xCBF43926, f"ECHEC crc32 en deux morceaux: obtenu=0x{got:08X} attendu=0xCBF43926"
