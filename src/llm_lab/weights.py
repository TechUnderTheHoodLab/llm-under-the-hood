"""Read a safetensors file by hand and take one number apart bit by bit (standard library only).

A safetensors file is: 8 bytes (little-endian u64) = length N of a JSON header, then N bytes of JSON
(name → dtype, shape, [start, end) byte offsets into the data block), then the raw tensor bytes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def read_header(path: Path) -> dict[str, Any]:
    """Return the header length, the parsed JSON header and where the data block starts."""
    with path.open("rb") as f:
        first8 = f.read(8)
        n = struct.unpack("<Q", first8)[0]
        header = json.loads(f.read(n))
    return {"first8_hex": first8.hex(" "), "header_len": n, "header": header, "data_start": 8 + n}


def summarize(path: Path) -> dict[str, Any]:
    """Summarise a safetensors file: tensor count, dtypes, total bytes, and a few example entries."""
    h = read_header(path)
    tensors = {k: v for k, v in h["header"].items() if k != "__metadata__"}
    dtypes: dict[str, int] = {}
    for v in tensors.values():
        dtypes[v["dtype"]] = dtypes.get(v["dtype"], 0) + 1
    data_bytes = max(v["data_offsets"][1] for v in tensors.values())
    return {
        "file_bytes": path.stat().st_size,
        "first8_hex": h["first8_hex"],
        "header_len": h["header_len"],
        "data_start": h["data_start"],
        "data_bytes": data_bytes,
        "tensors": len(tensors),
        "dtypes": dtypes,
        "metadata": h["header"].get("__metadata__"),
        "values": sum(_numel(v["shape"]) for v in tensors.values()),
    }


def entry(path: Path, name: str) -> dict[str, Any]:
    """Return the header entry of one tensor plus its absolute byte range in the file."""
    h = read_header(path)
    e = h["header"][name]
    a, b = e["data_offsets"]
    return {"name": name, **e, "file_start": h["data_start"] + a, "file_end": h["data_start"] + b}


def read_raw(path: Path, name: str, index: int = 0, count: int = 1) -> bytes:
    """Read the raw bytes of ``count`` consecutive values of tensor ``name``, starting at flat ``index``."""
    e = entry(path, name)
    size = DTYPE_BYTES[e["dtype"]]
    with path.open("rb") as f:
        f.seek(e["file_start"] + index * size)
        return f.read(count * size)


def _numel(shape: list[int]) -> int:
    """Number of values in a tensor of this shape."""
    n = 1
    for s in shape:
        n *= s
    return n


def bf16_bits(raw: bytes) -> dict[str, Any]:
    """Split two little-endian bytes of a bfloat16 into sign, exponent and mantissa and rebuild the value.

    bfloat16 = the top 16 bits of a float32: 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits.
    value = (−1)^sign × 2^(exponent − 127) × (1 + mantissa / 128) for normal numbers.
    """
    u = int.from_bytes(raw, "little")
    bits = f"{u:016b}"
    sign, exp, man = int(bits[0]), int(bits[1:9], 2), int(bits[9:], 2)
    value = struct.unpack("<f", struct.pack("<I", u << 16))[0]
    return {
        "bytes_hex": raw.hex(" "),
        "bits": bits,
        "sign": sign,
        "exponent": exp,
        "mantissa": man,
        "power": exp - 127,
        "fraction": 1 + man / 128,
        "value": value,
    }


def as_float32_bits(value: float) -> str:
    """The 32 bits of ``value`` stored as float32 (1 sign, 8 exponent, 23 mantissa)."""
    return f"{struct.unpack('<I', struct.pack('<f', value))[0]:032b}"


def as_float16_bits(value: float) -> str:
    """The 16 bits of ``value`` stored as IEEE float16 (1 sign, 5 exponent, 10 mantissa)."""
    return f"{struct.unpack('<H', struct.pack('<e', value))[0]:016b}"


def float16_value(value: float) -> float:
    """``value`` rounded to the nearest float16."""
    return struct.unpack("<e", struct.pack("<e", value))[0]


FORMATS = {  # name: (sign, exponent, mantissa bits, largest finite value)
    "float32": (1, 8, 23, 3.4028234663852886e38),
    "float16": (1, 5, 10, 65504.0),
    "bfloat16": (1, 8, 7, 3.3895313892515355e38),
}
