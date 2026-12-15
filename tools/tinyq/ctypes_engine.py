"""Call the C engine from Python through ctypes (libtinyq.so / libtinyq.dll).

Used by the benchmark to time the engine through the same Python harness as
ONNX Runtime and PyTorch, so the per-call overhead is comparable. The C-only
numbers come from tq_bench.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

TQ_MAX_OPS = 64


class _Op(ctypes.Structure):
    # Layout of tq_op in engine/include/tq/tinyq.h.
    _fields_ = [
        ("type", ctypes.c_int),
        ("in_h", ctypes.c_uint16), ("in_w", ctypes.c_uint16), ("in_c", ctypes.c_uint16),
        ("out_h", ctypes.c_uint16), ("out_w", ctypes.c_uint16), ("out_c", ctypes.c_uint16),
        ("zp_in", ctypes.c_int32), ("zp_out", ctypes.c_int32), ("m0", ctypes.c_int32), ("shift", ctypes.c_int32),
        ("weights", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("m0_pc", ctypes.c_void_p),
        ("shift_pc", ctypes.c_void_p), ("lut", ctypes.c_void_p),
    ]


class _Model(ctypes.Structure):
    _fields_ = [
        ("n_ops", ctypes.c_uint16), ("in_h", ctypes.c_uint16), ("in_w", ctypes.c_uint16),
        ("in_c", ctypes.c_uint16), ("n_classes", ctypes.c_uint16), ("ops", _Op * TQ_MAX_OPS),
    ]


class _Engine(ctypes.Structure):
    _fields_ = [("model", ctypes.c_void_p), ("pool", ctypes.c_void_p), ("buf", ctypes.c_void_p * 2),
                ("scratch", ctypes.c_void_p), ("scratch_stride", ctypes.c_size_t),
                ("packed", ctypes.c_void_p * TQ_MAX_OPS)]


def library_name() -> str:
    return "libtinyq.dll" if sys.platform == "win32" else "libtinyq.so"


class Engine:
    def __init__(self, lib_path: Path, model_path: Path):
        self._lib = ctypes.CDLL(str(lib_path))
        lib = self._lib
        lib.tq_read_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        lib.tq_model_parse.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_Model)]
        lib.tq_arena_bytes.argtypes = [ctypes.POINTER(_Model)]
        lib.tq_arena_bytes.restype = ctypes.c_size_t
        lib.tq_alloc_aligned.argtypes = [ctypes.c_size_t]
        lib.tq_alloc_aligned.restype = ctypes.c_void_p
        lib.tq_free_aligned.argtypes = [ctypes.c_void_p]
        lib.tq_engine_init.argtypes = [ctypes.POINTER(_Engine), ctypes.POINTER(_Model), ctypes.c_void_p, ctypes.c_size_t]
        lib.tq_run.argtypes = [ctypes.POINTER(_Engine), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_void_p]
        lib.tq_status_str.restype = ctypes.c_char_p

        sizes = (ctypes.c_size_t * 3)()
        lib.tq_abi_sizes(sizes)
        mine = (ctypes.sizeof(_Op), ctypes.sizeof(_Model), ctypes.sizeof(_Engine))
        if tuple(sizes) != mine:
            raise RuntimeError(f"ctypes layout {mine} does not match the library {tuple(sizes)}")

        self._blob = ctypes.c_void_p()
        size = ctypes.c_size_t()
        self._check(lib.tq_read_file(str(model_path).encode(), ctypes.byref(self._blob), ctypes.byref(size)))
        self._model = _Model()
        self._check(lib.tq_model_parse(self._blob, size, ctypes.byref(self._model)))
        arena_size = lib.tq_arena_bytes(ctypes.byref(self._model))
        self._arena = lib.tq_alloc_aligned(arena_size)
        if not self._arena:
            raise MemoryError("arena allocation failed")
        self._engine = _Engine()
        self._check(lib.tq_engine_init(ctypes.byref(self._engine), ctypes.byref(self._model), self._arena, arena_size))
        self.n_classes = self._model.n_classes
        self.tile_shape = (self._model.in_h, self._model.in_w, self._model.in_c)
        self._logits = np.empty(self.n_classes, dtype=np.int8)

    def _check(self, status: int) -> None:
        if status != 0:
            raise RuntimeError(f"tinyq: {self._lib.tq_status_str(status).decode()}")

    def run(self, tile: np.ndarray) -> np.ndarray:
        """int8 logits for one uint8 HWC tile (must be C-contiguous)."""
        if tile.dtype != np.uint8 or tile.shape != self.tile_shape or not tile.flags.c_contiguous:
            raise ValueError(f"expected a C-contiguous uint8 tile of shape {self.tile_shape}")
        self._check(self._lib.tq_run(ctypes.byref(self._engine), tile.ctypes.data, self._logits.ctypes.data,
                                     None, None, None))
        return self._logits

    def close(self) -> None:
        if self._arena:
            self._lib.tq_free_aligned(self._arena)
            self._arena = None
        if self._blob:
            self._lib.tq_free_aligned(self._blob)
            self._blob = ctypes.c_void_p()

    def __del__(self):
        self.close()
