"""ggml quantization formats used by the DeepFilterNet GGUF models.

Only the formats we emit are implemented: F32, F16, BF16, Q8_0 and Q4_1.
The block layouts and rounding behaviour mirror ggml/src/ggml-quants.c
(quantize_row_q8_0_ref / quantize_row_q4_1_ref), so a file produced here
dequantizes identically inside ggml.

Conventions: tensors are passed as C-contiguous numpy arrays in *torch*
dimension order, i.e. the last axis is ggml's ne[0] (the fastest moving
dimension). Quantization blocks therefore run along the last axis. The GGUF
writer reverses the shape when storing tensor dimensions.
"""

from __future__ import annotations

import numpy as np

# ggml_type values (see ggml/include/ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

QK = 32  # elements per block for q8_0 / q4_1

TYPE_INFO = {
    "f32": (GGML_TYPE_F32, 4, 1),
    "f16": (GGML_TYPE_F16, 2, 1),
    "bf16": (GGML_TYPE_BF16, 2, 1),
    "q8_0": (GGML_TYPE_Q8_0, 34, 32),
    "q4_1": (GGML_TYPE_Q4_1, 20, 32),
}


def type_id(qtype: str) -> int:
    return TYPE_INFO[qtype][0]


def type_size(qtype: str) -> int:
    return TYPE_INFO[qtype][1]


def blck_size(qtype: str) -> int:
    return TYPE_INFO[qtype][2]


def nbytes(qtype: str, n_elements: int) -> int:
    _, size, blck = TYPE_INFO[qtype]
    if blck == 1:
        return size * n_elements
    assert n_elements % blck == 0, (qtype, n_elements)
    return size * (n_elements // blck)


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def _round_half_away(x: np.ndarray) -> np.ndarray:
    """C roundf(): round half away from zero (not numpy's half-to-even)."""
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def encode_bf16(a: np.ndarray) -> bytes:
    f = _f32(a).reshape(-1)
    u = f.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    return rounded.astype("<u2").tobytes()


def encode_f16(a: np.ndarray) -> bytes:
    return _f32(a).astype(np.float16).tobytes()


def encode_f32(a: np.ndarray) -> bytes:
    return _f32(a).tobytes()


def encode_q8_0(a: np.ndarray) -> bytes:
    f = _f32(a)
    if f.size == 0:
        return b""
    assert f.size % QK == 0, f"q8_0 needs ne0 % 32 == 0, got {f.size}"
    blocks = f.reshape(-1, QK)
    amax = np.abs(blocks).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1.0), np.float32(0.0))
    q = _round_half_away(blocks * inv[:, None])
    q = np.clip(q, -128, 127).astype(np.int8)
    nb = blocks.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def encode_q4_1(a: np.ndarray) -> bytes:
    f = _f32(a)
    if f.size == 0:
        return b""
    assert f.size % QK == 0, f"q4_1 needs ne0 % 32 == 0, got {f.size}"
    blocks = f.reshape(-1, QK)
    mn = blocks.min(axis=1)
    mx = blocks.max(axis=1)
    d = ((mx - mn) / np.float32(15.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1.0), np.float32(0.0))
    x = (blocks - mn[:, None]) * inv[:, None]
    q = np.minimum(np.float32(15.0), np.trunc(x + np.float32(0.5))).astype(np.uint8)
    # ggml packs low nibble = element j, high nibble = element j + 16
    qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    nb = blocks.shape[0]
    out = np.empty((nb, 20), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = mn.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 4:] = qs
    return out.tobytes()


ENCODERS = {
    "f32": encode_f32,
    "f16": encode_f16,
    "bf16": encode_bf16,
    "q8_0": encode_q8_0,
    "q4_1": encode_q4_1,
}


def encode(a: np.ndarray, qtype: str) -> bytes:
    """Encode `a` (ggml dim order) with the given ggml type name."""
    a = np.ascontiguousarray(a)
    if qtype in ("q8_0", "q4_1"):
        assert a.shape[-1] % QK == 0, (qtype, a.shape)
    return ENCODERS[qtype](a)


# ---------------------------------------------------------------------------
# decoders (used for round-trip validation only)
# ---------------------------------------------------------------------------


def decode_bf16(buf: bytes) -> np.ndarray:
    u = np.frombuffer(buf, dtype="<u2").astype(np.uint32)
    return (u << np.uint32(16)).view(np.float32)


def decode_f16(buf: bytes) -> np.ndarray:
    return np.frombuffer(buf, dtype="<f2").astype(np.float32)


def decode_f32(buf: bytes) -> np.ndarray:
    return np.frombuffer(buf, dtype="<f4").copy()


def decode_q8_0(buf: bytes) -> np.ndarray:
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 34)
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1, 1)
    q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)


def decode_q4_1(buf: bytes) -> np.ndarray:
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 20)
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
    m = raw[:, 2:4].copy().view("<f2").astype(np.float32).reshape(-1)
    qs = raw[:, 4:]
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    vals = np.concatenate([lo, hi], axis=1)
    return (vals * d[:, None] + m[:, None]).reshape(-1)


DECODERS = {
    "f32": decode_f32,
    "f16": decode_f16,
    "bf16": decode_bf16,
    "q8_0": decode_q8_0,
    "q4_1": decode_q4_1,
}


def decode(buf: bytes, qtype: str) -> np.ndarray:
    return DECODERS[qtype](buf)
