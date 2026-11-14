"""Turn the QDQ ONNX model into the integer op list of tinyq.ops.

The parser is deliberately strict. It walks the graph from the input and only
accepts the exact patterns this model produces; anything else (a BatchNorm
left unfused, an asymmetric weight, a stride 2 conv...) raises instead of
being half-supported. A general ONNX importer is out of scope (docs/SPEC.md).

What the graph looks like, read from the file itself (onnx.quantize 0.1.0):

    tiles(uint8) -> Cast -> /255 -> -mean -> /std -> Q(s_in, z_in)
    per block, conv A:  DQ -> Conv -> Q(s_c, z_c) -> DQ -> Relu -> Q(s_r, 0)
    per block, conv B:  DQ -> Conv -> Q(s_c, z_c) -> DQ -> Relu -> MaxPool -> Q(s_p, 0)
    last block, conv B: ...  -> DQ -> Relu -> MaxPool -> GlobalAveragePool -> Flatten -> Q(s_g, 0)
    head:               DQ -> Gemm -> Q(s_l, z_l) -> DQ -> logits

BatchNorm is already folded into the conv weights and biases (no BN node), and
every conv output is quantized twice: once right after the conv, with a
zero-point because it can be negative, and once after ReLU (or after pooling).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from tinyq import quant
from tinyq.ops import Op, OpType

_UINT8_TO_INT8 = 128


class UnsupportedGraphError(ValueError):
    """The ONNX graph does not have the structure this extractor understands."""


class _Graph:
    def __init__(self, model: onnx.ModelProto):
        g = model.graph
        self.inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.consumers: dict[str, list[onnx.NodeProto]] = {}
        self.producer: dict[str, onnx.NodeProto] = {}
        for node in g.node:
            for name in node.input:
                self.consumers.setdefault(name, []).append(node)
            for name in node.output:
                self.producer[name] = node
        self.input_name = g.input[0].name
        self.output_names = [o.name for o in g.output]

    def only_consumer(self, tensor: str, op_type: str | None = None) -> onnx.NodeProto:
        nodes = self.consumers.get(tensor, [])
        if len(nodes) != 1:
            raise UnsupportedGraphError(f"{tensor} has {len(nodes)} consumers, expected 1")
        node = nodes[0]
        if op_type is not None and node.op_type != op_type:
            raise UnsupportedGraphError(f"{tensor} feeds {node.op_type}, expected {op_type}")
        return node

    def const(self, name: str) -> np.ndarray:
        if name in self.inits:
            return self.inits[name]
        node = self.producer.get(name)
        if node is not None and node.op_type == "Constant":
            return numpy_helper.to_array(node.attribute[0].t)
        raise UnsupportedGraphError(f"{name} is not a constant")

    def dequantized_init(self, tensor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(quantized values, scale, zero-point) of a DequantizeLinear fed by initializers."""
        node = self.producer.get(tensor)
        if node is None or node.op_type != "DequantizeLinear":
            raise UnsupportedGraphError(f"{tensor} is not produced by DequantizeLinear")
        q, s, z = (self.const(n) for n in node.input)
        return q, s, z

    def attrs(self, node: onnx.NodeProto) -> dict:
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _qparams(g: _Graph, q_node: onnx.NodeProto) -> tuple[np.float32, int]:
    """Scale and zero-point of a per-tensor uint8 QuantizeLinear, zero-point moved to int8."""
    if q_node.op_type != "QuantizeLinear":
        raise UnsupportedGraphError(f"expected QuantizeLinear, got {q_node.op_type}")
    scale = g.const(q_node.input[1])
    zp = g.const(q_node.input[2])
    if scale.size != 1 or zp.dtype != np.uint8:
        raise UnsupportedGraphError(f"{q_node.name}: expected per-tensor uint8 quantization")
    return np.float32(scale.reshape(())), int(zp.reshape(())) - _UINT8_TO_INT8


def _next_dq(g: _Graph, q_node: onnx.NodeProto) -> onnx.NodeProto:
    return g.only_consumer(q_node.output[0], "DequantizeLinear")


def _input_lut(g: _Graph) -> tuple[Op, onnx.NodeProto]:
    """Fold Cast, /255, -mean, /std and the first QuantizeLinear into 3 x 256 table entries.

    The arithmetic copies the graph in float32, op by op and in the same order,
    then quantizes with round-half-to-even and saturation like QuantizeLinear.
    Since every float32 op is correctly rounded, this is the same value ONNX
    Runtime computes, for each of the 256 possible bytes.
    """
    cast = g.only_consumer(g.input_name, "Cast")
    div255 = g.only_consumer(cast.output[0], "Div")
    sub = g.only_consumer(div255.output[0], "Sub")
    divstd = g.only_consumer(sub.output[0], "Div")
    q = g.only_consumer(divstd.output[0], "QuantizeLinear")
    scale, zp_int8 = _qparams(g, q)

    denom = g.const(div255.input[1]).astype(np.float32)
    mean = g.const(sub.input[1]).astype(np.float32).reshape(-1)
    std = g.const(divstd.input[1]).astype(np.float32).reshape(-1)
    if mean.size != 3 or std.size != 3:
        raise UnsupportedGraphError("expected per-channel mean/std for 3 channels")

    pixel = np.arange(256, dtype=np.float32)
    lut = np.empty((3, 256), dtype=np.int8)
    for c in range(3):
        x = ((pixel / denom) - mean[c]) / std[c]  # float32 throughout
        q_u8 = np.clip(np.rint(x / scale) + (zp_int8 + _UINT8_TO_INT8), 0, 255)
        lut[c] = (q_u8.astype(np.int16) - _UINT8_TO_INT8).astype(np.int8)

    op = Op(OpType.INPUT_LUT, "input", (64, 64, 3), (64, 64, 3), zp_out=zp_int8, lut=lut,
            info={"scale_out": float(scale)})
    return op, q


def _conv(g: _Graph, dq_in: onnx.NodeProto, s_in: np.float32, zp_in: int,
          shape: tuple[int, int, int], name: str) -> tuple[Op, onnx.NodeProto]:
    conv = g.only_consumer(dq_in.output[0], "Conv")
    a = g.attrs(conv)
    if (a.get("kernel_shape") != [3, 3] or a.get("strides", [1, 1]) != [1, 1]
            or a.get("pads") != [1, 1, 1, 1] or a.get("group", 1) != 1
            or a.get("dilations", [1, 1]) != [1, 1]):
        raise UnsupportedGraphError(f"{conv.name}: only 3x3, stride 1, pad 1 convs are supported")
    w_q, w_s, w_z = g.dequantized_init(conv.input[1])
    b_q, b_s, b_z = g.dequantized_init(conv.input[2])
    cout, cin = w_q.shape[:2]
    if cin != shape[2] or w_q.dtype != np.int8 or np.any(w_z != 0):
        raise UnsupportedGraphError(f"{conv.name}: expected symmetric int8 weights with Cin={shape[2]}")
    if b_q.dtype != np.int32 or np.any(b_z != 0):
        raise UnsupportedGraphError(f"{conv.name}: expected int32 bias with zero-point 0")
    expected_bias_scale = (s_in * w_s.astype(np.float32)).astype(np.float32)
    if not np.allclose(b_s, expected_bias_scale, rtol=1e-6, atol=0):
        raise UnsupportedGraphError(f"{conv.name}: bias scale is not s_in * s_w")

    q_out = g.only_consumer(conv.output[0], "QuantizeLinear")
    s_out, zp_out = _qparams(g, q_out)

    weights = np.ascontiguousarray(w_q.transpose(0, 2, 3, 1))  # OIHW -> OHWI, matches NHWC
    w_sum = weights.reshape(cout, -1).astype(np.int64).sum(axis=1)
    bias = b_q.astype(np.int64) - zp_in * w_sum
    m0, sh = zip(*(quant.quantize_multiplier(float(s_in) * float(ws) / float(s_out)) for ws in w_s))

    # Worst-case |accumulator| must fit in int32 (the C engine accumulates in int32).
    k = 9 * cin
    worst = k * 128 * 128 + np.abs(bias).max()
    if worst >= 1 << 31:
        raise UnsupportedGraphError(f"{conv.name}: accumulator may overflow int32 ({worst})")

    op = Op(OpType.CONV3X3, name, shape, (shape[0], shape[1], cout), zp_in=zp_in, zp_out=zp_out,
            weights=weights, bias=bias.astype(np.int32),
            m0_per_channel=np.array(m0, dtype=np.int32), shift_per_channel=np.array(sh, dtype=np.int32),
            info={"scale_in": float(s_in), "scale_out": float(s_out), "onnx_node": conv.name})
    return op, q_out


def _relu_requant(name: str, shape, s_in, zp_in, s_out, zp_out, divisor: int = 1,
                  op_type: OpType = OpType.RELU_REQUANT, out_shape=None) -> Op:
    if zp_out != -_UINT8_TO_INT8:
        raise UnsupportedGraphError(f"{name}: output after ReLU should have uint8 zero-point 0")
    m0, sh = quant.quantize_multiplier(float(s_in) / (divisor * float(s_out)))
    return Op(op_type, name, shape, out_shape or shape, zp_in=zp_in, zp_out=zp_out, m0=m0, shift=sh,
              info={"scale_in": float(s_in), "scale_out": float(s_out), "divisor": divisor})


def extract(path: Path) -> list[Op]:
    """Parse the QDQ model at `path` into the list of integer ops, in execution order."""
    g = _Graph(onnx.load(str(path)))
    ops: list[Op] = []

    lut_op, q = _input_lut(g)
    ops.append(lut_op)
    s, zp = _qparams(g, q)
    shape = (64, 64, 3)
    block = 0

    while True:
        dq = _next_dq(g, q)
        nxt = g.only_consumer(dq.output[0])

        if nxt.op_type == "Gemm":
            return ops + [_linear(g, dq, s, zp, shape)]
        if nxt.op_type != "Conv":
            raise UnsupportedGraphError(f"unexpected {nxt.op_type} after {dq.name}")

        # Conv A of the block: conv, then ReLU with its own quantization.
        conv_a, q = _conv(g, dq, s, zp, shape, f"block{block}.conv_a")
        ops.append(conv_a)
        shape = conv_a.out_shape
        relu = g.only_consumer(_next_dq(g, q).output[0], "Relu")
        q = g.only_consumer(relu.output[0], "QuantizeLinear")
        s_r, zp_r = _qparams(g, q)
        ops.append(_relu_requant(f"block{block}.relu_a", shape, conv_a.info["scale_out"], conv_a.zp_out,
                                 s_r, zp_r))
        s, zp = s_r, zp_r

        # Conv B: conv, then ReLU -> MaxPool in float. Max commutes with the
        # (increasing) dequantization and with ReLU, so pooling the int8 conv
        # output first and applying ReLU + requantization after is exact.
        conv_b, q_b = _conv(g, _next_dq(g, q), s, zp, shape, f"block{block}.conv_b")
        ops.append(conv_b)
        relu = g.only_consumer(_next_dq(g, q_b).output[0], "Relu")
        pool = g.only_consumer(relu.output[0], "MaxPool")
        pa = g.attrs(pool)
        if pa.get("kernel_shape") != [2, 2] or pa.get("strides") != [2, 2] or pa.get("ceil_mode", 0) != 0:
            raise UnsupportedGraphError(f"{pool.name}: only 2x2 stride 2 max pooling is supported")
        pooled = (shape[0] // 2, shape[1] // 2, conv_b.out_shape[2])
        ops.append(Op(OpType.MAXPOOL2X2, f"block{block}.pool", conv_b.out_shape, pooled,
                      zp_in=conv_b.zp_out, zp_out=conv_b.zp_out))

        after_pool = g.only_consumer(pool.output[0])
        if after_pool.op_type == "QuantizeLinear":
            s_p, zp_p = _qparams(g, after_pool)
            ops.append(_relu_requant(f"block{block}.relu_b", pooled, conv_b.info["scale_out"],
                                     conv_b.zp_out, s_p, zp_p))
            q, s, zp, shape = after_pool, s_p, zp_p, pooled
        elif after_pool.op_type == "GlobalAveragePool":
            flatten = g.only_consumer(after_pool.output[0], "Flatten")
            q = g.only_consumer(flatten.output[0], "QuantizeLinear")
            s_g, zp_g = _qparams(g, q)
            ops.append(_relu_requant(f"block{block}.relu_gap", pooled, conv_b.info["scale_out"],
                                     conv_b.zp_out, s_g, zp_g, divisor=pooled[0] * pooled[1],
                                     op_type=OpType.RELU_GAP_REQUANT, out_shape=(1, 1, pooled[2])))
            s, zp, shape = s_g, zp_g, (1, 1, pooled[2])
        else:
            raise UnsupportedGraphError(f"unexpected {after_pool.op_type} after {pool.name}")
        block += 1


def _linear(g: _Graph, dq_in: onnx.NodeProto, s_in, zp_in, shape) -> Op:
    gemm = g.only_consumer(dq_in.output[0], "Gemm")
    a = g.attrs(gemm)
    if a.get("transB") != 1 or a.get("alpha", 1.0) != 1.0 or a.get("beta", 1.0) != 1.0:
        raise UnsupportedGraphError(f"{gemm.name}: expected y = x W^T + b")
    w_q, w_s, w_z = g.dequantized_init(gemm.input[1])
    b_q, b_s, b_z = g.dequantized_init(gemm.input[2])
    if w_q.dtype != np.int8 or np.any(w_z != 0) or np.any(b_z != 0):
        raise UnsupportedGraphError(f"{gemm.name}: expected symmetric int8 weights")
    q_out = g.only_consumer(gemm.output[0], "QuantizeLinear")
    s_out, zp_out = _qparams(g, q_out)
    dq_out = _next_dq(g, q_out)
    if dq_out.output[0] not in g.output_names:
        raise UnsupportedGraphError("the head output is not the graph output")

    cout = w_q.shape[0]
    bias = b_q.astype(np.int64) - zp_in * w_q.astype(np.int64).sum(axis=1)
    m0, sh = zip(*(quant.quantize_multiplier(float(s_in) * float(ws) / float(s_out)) for ws in w_s))
    return Op(OpType.LINEAR, "head", (1, 1, shape[2]), (1, 1, cout), zp_in=zp_in, zp_out=zp_out,
              weights=np.ascontiguousarray(w_q), bias=bias.astype(np.int32),
              m0_per_channel=np.array(m0, dtype=np.int32), shift_per_channel=np.array(sh, dtype=np.int32),
              info={"scale_in": float(s_in), "scale_out": float(s_out), "onnx_node": gemm.name})
