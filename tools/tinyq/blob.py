"""model.tq: the file the C engine loads. Written here, read back here for tests.

Layout (little-endian, every array 16-byte aligned for SIMD loads):

    header      24 bytes
    op table    n_ops x 48 bytes
    data        arrays referenced by offset from the start of the data section
    crc32       4 bytes, zlib CRC-32 of everything before it

Header:   magic "TQM1" | u16 version | u16 n_ops | u16 in_h | u16 in_w | u16 in_c
          | u16 n_classes | u32 data_offset | u32 data_size
Op entry: u8 type | u8 reserved | u16 in_h | u16 in_w | u16 in_c | u16 out_c
          | i16 zp_in | i16 zp_out | i32 m0 | i16 shift | u16 reserved
          | u32 off_weights | u32 off_bias | u32 off_m0 | u32 off_shift | u32 off_lut
          | 6 bytes padding
Missing arrays have offset 0xFFFFFFFF. Weights are int8 (conv: Cout x 3 x 3 x Cin,
linear: Cout x Cin), bias / m0 / shift are int32 per output channel, the input
LUT is int8 3 x 256.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from tinyq.ops import Op, OpType

MAGIC = b"TQM1"
VERSION = 1
HEADER = struct.Struct("<4sHHHHHHII")
OP_ENTRY = struct.Struct("<BBHHHHhhihH5I6x")
NO_ARRAY = 0xFFFFFFFF
ALIGN = 16

assert HEADER.size == 24 and OP_ENTRY.size == 48


class BlobError(ValueError):
    """The file is not a valid model.tq."""


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def serialize(ops: list[Op]) -> bytes:
    data = bytearray()

    def put(arr: np.ndarray | None, dtype) -> int:
        if arr is None:
            return NO_ARRAY
        data.extend(b"\0" * (_align(len(data)) - len(data)))
        offset = len(data)
        data.extend(np.ascontiguousarray(arr, dtype=np.dtype(dtype).newbyteorder("<")).tobytes())
        return offset

    entries = bytearray()
    for op in ops:
        h, w, cin = op.in_shape
        entries += OP_ENTRY.pack(
            int(op.type), 0, h, w, cin, op.out_shape[2], op.zp_in, op.zp_out, op.m0, op.shift, 0,
            put(op.weights, np.int8), put(op.bias, np.int32), put(op.m0_per_channel, np.int32),
            put(op.shift_per_channel, np.int32), put(op.lut, np.int8))

    data_offset = _align(HEADER.size + len(entries))
    in_h, in_w, in_c = ops[0].in_shape
    header = HEADER.pack(MAGIC, VERSION, len(ops), in_h, in_w, in_c, ops[-1].out_shape[2],
                         data_offset, len(data))
    body = header + entries + b"\0" * (data_offset - HEADER.size - len(entries)) + bytes(data)
    return body + struct.pack("<I", zlib.crc32(body))


def write(ops: list[Op], path: Path) -> bytes:
    blob = serialize(ops)
    path.write_bytes(blob)
    return blob


def parse(blob: bytes) -> list[Op]:
    """Inverse of serialize(), with the same checks the C loader will do."""
    if len(blob) < HEADER.size + 4:
        raise BlobError("file too short")
    body, (crc,) = blob[:-4], struct.unpack("<I", blob[-4:])
    if zlib.crc32(body) != crc:
        raise BlobError("CRC-32 mismatch")
    magic, version, n_ops, *_, data_offset, data_size = HEADER.unpack_from(body)
    if magic != MAGIC or version != VERSION:
        raise BlobError(f"unsupported magic/version {magic!r} v{version}")
    if data_offset + data_size != len(body):
        raise BlobError("data section size does not match the file size")
    data = body[data_offset:]

    def get(offset: int, dtype, count: int, shape=None):
        if offset == NO_ARRAY:
            return None
        nbytes = count * np.dtype(dtype).itemsize
        if offset + nbytes > len(data):
            raise BlobError("array runs past the end of the data section")
        arr = np.frombuffer(data, dtype=np.dtype(dtype).newbyteorder("<"), count=count, offset=offset)
        return arr.astype(dtype).reshape(shape if shape is not None else count)

    ops = []
    for i in range(n_ops):
        (t, _, h, w, cin, cout, zp_in, zp_out, m0, shift, _, o_w, o_b, o_m0, o_sh, o_lut
         ) = OP_ENTRY.unpack_from(body, HEADER.size + i * OP_ENTRY.size)
        typ = OpType(t)
        if typ == OpType.CONV3X3:
            wshape, out_hw = (cout, 3, 3, cin), (h, w)
        elif typ == OpType.LINEAR:
            wshape, out_hw = (cout, cin), (1, 1)
        else:
            wshape = None
            out_hw = {OpType.MAXPOOL2X2: (h // 2, w // 2), OpType.RELU_GAP_REQUANT: (1, 1)}.get(typ, (h, w))
        ops.append(Op(
            typ, f"op{i}", (h, w, cin), (*out_hw, cout), zp_in=zp_in, zp_out=zp_out, m0=m0, shift=shift,
            weights=get(o_w, np.int8, int(np.prod(wshape)), wshape) if wshape else None,
            bias=get(o_b, np.int32, cout), m0_per_channel=get(o_m0, np.int32, cout),
            shift_per_channel=get(o_sh, np.int32, cout), lut=get(o_lut, np.int8, 3 * 256, (3, 256))))
    return ops
