"""最小 safetensors 读写（纯 numpy），让解码器权重不依赖 torch 就能加载。

CellGemma 的 13 个 ExpressionDecoder 只有几万个参数，但格式是 safetensors。
为了能在没有 torch 的机器上做「解码复原」，这里手写解析：

    文件 = [8 字节小端 u64 header_len][header_len 字节 JSON][张量数据区]

header 形如 {"w.weight": {"dtype": "F32", "shape": [32, 13],
                          "data_offsets": [0, 1664]}, "__metadata__": {...}}
data_offsets 是相对数据区起点的字节偏移。

支持读取 F32/F16/BF16/F64/I64/I32/I16/I8/U8/BOOL；写入只支持 F32（只用于测试）。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

__all__ = ["read_safetensors", "write_safetensors_f32", "DTYPE_MAP"]

# safetensors dtype -> numpy dtype（BF16 单独处理）
_DTYPE_LOOKUP = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}

DTYPE_MAP = dict(_DTYPE_LOOKUP, BF16="<bf16>")


def _decode_bf16(buf: np.ndarray) -> np.ndarray:
    """bf16 -> float32：把 16 位尾数左移 16 位当作 float32 的位模式。"""
    u16 = buf.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """读取 safetensors，返回 {name: np.ndarray}（BF16 已转 float32）。"""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path.name}: 文件太短，不是 safetensors")

    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len <= 0 or 8 + header_len > len(raw):
        raise ValueError(f"{path.name}: header 长度非法 ({header_len})")

    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data = raw[8 + header_len :]
    header.pop("__metadata__", None)

    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        if end > len(data):
            raise ValueError(f"{path.name}: {name} 的 data_offsets 越界")
        shape = tuple(info["shape"])
        dtype = info["dtype"]
        chunk = data[begin:end]

        if dtype == "BF16":
            arr = _decode_bf16(np.frombuffer(chunk, dtype=np.uint16, count=int(np.prod(shape) or 1)))
        elif dtype in _DTYPE_LOOKUP:
            np_dtype = np.dtype(_DTYPE_LOOKUP[dtype]).newbyteorder("<")
            arr = np.frombuffer(chunk, dtype=np_dtype, count=int(np.prod(shape) or 1))
        else:
            raise ValueError(f"{path.name}: 不支持的 dtype {dtype}")

        out[name] = np.ascontiguousarray(arr.reshape(shape))
    return out


def write_safetensors_f32(path: str | Path, tensors: dict[str, np.ndarray]) -> None:
    """写 F32 safetensors（仅用于自测构造假权重）。"""
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        b = a.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        blobs.append(b)
        offset += len(b)

    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))


if __name__ == "__main__":
    # 自检：写 -> 读 -> 比对
    import tempfile

    t = {
        "a.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b.bias": np.array([1.5, -2.5], dtype=np.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.safetensors"
        write_safetensors_f32(p, t)
        got = read_safetensors(p)
    for k, v in t.items():
        assert np.array_equal(got[k], v), f"roundtrip 不一致: {k}"
    print("safetensors 读写自检通过：", {k: v.shape for k, v in got.items()})
