"""Minimal exact GGUF v2/v3 header reader & byte-size helpers (zero external deps)."""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"

# (name, block_elements, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("T40", 256, 0),
    42: ("T42", 256, 0),
}


def type_name(tid: int) -> str:
    return GGML_TYPES[tid][0] if tid in GGML_TYPES else f"T{tid}"


def tensor_nbytes(dims: tuple[int, ...], tid: int) -> int | None:
    if tid not in GGML_TYPES:
        return None
    _, blck, bsz = GGML_TYPES[tid]
    if bsz == 0:
        return None
    numel = 1
    for d in dims:
        numel *= d
    if numel % blck != 0:
        raise ValueError(f"numel {numel} (dims={dims}) not divisible by block size {blck} for {type_name(tid)}")
    return (numel // blck) * bsz


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _skip_kv_val(f: BinaryIO, vt: int) -> object | None:
    if vt == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vt == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vt == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vt == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vt == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vt == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vt == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vt == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 256:
            return f.read(n).decode("utf-8", "replace")
        f.seek(n, 1)
        return None
    if vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if et in fixed:
            f.seek(cnt * fixed[et], 1)
        else:
            for _ in range(cnt):
                _skip_kv_val(f, et)
        return None
    if vt == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vt == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vt == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF KV type {vt}")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    tid: int
    rel_offset: int
    nbytes: int  # exact byte length (computed via type or gap to next tensor)

    @property
    def tname(self) -> str:
        return type_name(self.tid)


@dataclass(frozen=True)
class GgufHeader:
    path: Path
    file_size: int
    version: int
    n_tensors: int
    n_kv: int
    kv_end_offset: int  # byte offset where tensor info array begins
    tensor_info_end_offset: int
    data_offset: int
    alignment: int
    scalar_kv: dict[str, object]
    tensors: tuple[TensorInfo, ...]

    def by_name(self) -> dict[str, TensorInfo]:
        return {t.name: t for t in self.tensors}


def read_gguf_header(path: str | Path) -> GgufHeader:
    p = Path(path)
    fsize = p.stat().st_size
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{p}: invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {version}")
        scalar_kv: dict[str, object] = {}
        for _ in range(n_kv):
            kl = struct.unpack("<Q", f.read(8))[0]
            key = f.read(kl).decode("utf-8", "replace")
            vt = struct.unpack("<I", f.read(4))[0]
            val = _skip_kv_val(f, vt)
            if val is not None:
                scalar_kv[key] = val
        kv_end = f.tell()
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            nl = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nl).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tid, rel_off = struct.unpack("<IQ", f.read(12))
            raw_tensors.append((name, dims, tid, rel_off))
        ti_end = f.tell()

    alignment = int(scalar_kv.get("general.alignment", 32))
    data_offset = align_up(ti_end, alignment)

    # Sort copy by rel_offset to infer byte length for non-standard custom types (e.g. T40/T42)
    by_off = sorted(range(len(raw_tensors)), key=lambda i: raw_tensors[i][3])
    span_by_idx: dict[int, int] = {}
    for pos, idx in enumerate(by_off):
        cur_off = raw_tensors[idx][3]
        nxt_off = raw_tensors[by_off[pos + 1]][3] if pos + 1 < len(by_off) else (fsize - data_offset)
        span_by_idx[idx] = max(0, nxt_off - cur_off)

    tensors: list[TensorInfo] = []
    for idx, (name, dims, tid, rel_off) in enumerate(raw_tensors):
        exact = tensor_nbytes(dims, tid)
        tensors.append(TensorInfo(name=name, dims=dims, tid=tid, rel_offset=rel_off, nbytes=exact if exact is not None else span_by_idx[idx]))

    return GgufHeader(
        path=p,
        file_size=fsize,
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        kv_end_offset=kv_end,
        tensor_info_end_offset=ti_end,
        data_offset=data_offset,
        alignment=alignment,
        scalar_kv=scalar_kv,
        tensors=tuple(tensors),
    )


def sha256_slice(f: BinaryIO, start: int, length: int, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    f.seek(start)
    rem = length
    while rem > 0:
        buf = f.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF reading {length} bytes at {start}")
        h.update(buf)
        rem -= len(buf)
    return h.hexdigest()
