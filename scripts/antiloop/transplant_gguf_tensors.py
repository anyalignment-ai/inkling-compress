#!/usr/bin/env python3
"""Exact streaming GGUF packed-tensor transplant tool (zero GPU, zero Modal).

Copies selected packed tensors (e.g. Q3_K ffn_down_exps / ffn_gate_up_exps) from a
same-checkpoint donor GGUF (p2_c1b Q3_K) into a base GGUF (Champion Q2_K), preserving:
  - exact GGUF header & metadata KV bytes verbatim
  - exact tensor ordering & dims
  - exact general.alignment padding & recomputed relative offsets
  - optional --max-gib cap (default 8.000 GiB)
  - SHA-256 verification of swapped (and optionally all untouched) tensors.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_io import align_up, read_gguf_header, sha256_slice

CHUNK = 8 * 1024 * 1024


def copy_range(src, dst, start: int, length: int) -> None:
    src.seek(start)
    rem = length
    while rem > 0:
        buf = src.read(min(CHUNK, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF copying {length} B from offset {start}")
        dst.write(buf)
        rem -= len(buf)


def parse_layer_spec(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            a, b = part.split("..", 1)
            out.extend(range(int(a), int(b) + 1))
        elif "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def expand_swap_names(
    base_names: set[str],
    tensors: list[str],
    layers: str,
    kind: str,
) -> list[str]:
    chosen: list[str] = []
    for name in tensors:
        name = name.strip()
        if name:
            chosen.append(name)
    if layers:
        for lidx in parse_layer_spec(layers):
            if kind in ("down", "both"):
                chosen.append(f"blk.{lidx}.ffn_down_exps.weight")
            if kind in ("gate_up", "both"):
                cand = f"blk.{lidx}.ffn_gate_up_exps.weight"
                if cand in base_names:
                    chosen.append(cand)
                else:
                    chosen.append(f"blk.{lidx}.ffn_gate_exps.weight")
                    chosen.append(f"blk.{lidx}.ffn_up_exps.weight")
    dedup = list(dict.fromkeys(chosen))
    missing = [n for n in dedup if n not in base_names]
    if missing:
        raise ValueError(f"Requested tensor(s) not in base GGUF: {missing}")
    return dedup


def transplant(
    base_path: Path,
    donor_path: Path,
    out_path: Path,
    swap_names: list[str],
    max_gib: float = 8.0,
    verify: str = "swapped",
    dry_run: bool = False,
) -> dict:
    t0 = time.monotonic()
    hb = read_gguf_header(base_path)
    hd = read_gguf_header(donor_path)
    mb = hb.by_name()
    md = hd.by_name()

    if hb.version != hd.version:
        raise ValueError(f"GGUF version mismatch: base={hb.version} donor={hd.version}")
    swap_set = set(swap_names)
    for name in swap_names:
        if name not in mb:
            raise ValueError(f"Missing in base: {name}")
        if name not in md:
            raise ValueError(f"Missing in donor: {name}")
        if mb[name].dims != md[name].dims:
            raise ValueError(f"Dims mismatch on {name}: base={mb[name].dims} donor={md[name].dims}")

    # Recompute exact tensor info blob & aligned data offsets
    alignment = hb.alignment
    ti_buf = bytearray()
    plan: list[tuple[str, bool, int, int, int, int]] = []  # (name, from_donor, src_abs, nbytes, new_rel, tid)
    cur_rel = 0
    for tb in hb.tensors:
        from_donor = tb.name in swap_set
        ts = md[tb.name] if from_donor else tb
        src_abs = (hd.data_offset if from_donor else hb.data_offset) + ts.rel_offset
        cur_rel = align_up(cur_rel, alignment)
        plan.append((tb.name, from_donor, src_abs, ts.nbytes, cur_rel, ts.tid))
        nb = tb.name.encode("utf-8")
        ti_buf += struct.pack("<Q", len(nb))
        ti_buf += nb
        ti_buf += struct.pack("<I", len(ts.dims))
        ti_buf += struct.pack(f"<{len(ts.dims)}Q", *ts.dims)
        ti_buf += struct.pack("<IQ", ts.tid, cur_rel)
        cur_rel += ts.nbytes

    new_ti_end = hb.kv_end_offset + len(ti_buf)
    new_data_offset = align_up(new_ti_end, alignment)
    final_size = new_data_offset + cur_rel
    delta_bytes = final_size - hb.file_size
    cap_bytes = int(max_gib * (1024 ** 3)) if max_gib > 0 else 0

    print(
        f"[plan] swap {len(swap_names)} tensor(s): base={hb.file_size/1024**3:.4f} GiB -> "
        f"out={final_size/1024**3:.4f} GiB ({delta_bytes/1024**2:+.2f} MiB)"
    )
    for name in swap_names:
        tb, td = mb[name], md[name]
        print(f"  {name}: {tb.tname} ({tb.nbytes/1024**2:.2f} MiB) -> {td.tname} ({td.nbytes/1024**2:.2f} MiB)")

    if cap_bytes > 0 and final_size > cap_bytes:
        over = (final_size - cap_bytes) / (1024 ** 2)
        raise ValueError(
            f"Output size {final_size:,} B ({final_size/1024**3:.4f} GiB) exceeds --max-gib {max_gib:.3f} "
            f"by {over:.2f} MiB!"
        )

    if dry_run:
        return {"dry_run": True, "final_size": final_size, "delta_bytes": delta_bytes, "swapped": swap_names}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(base_path, "rb") as fb, open(donor_path, "rb") as fd, open(tmp_path, "wb") as fo:
        # 1. Exact GGUF header + KV bytes verbatim from base
        copy_range(fb, fo, 0, hb.kv_end_offset)
        # 2. Updated tensor info records
        fo.write(ti_buf)
        pad_hdr = new_data_offset - new_ti_end
        if pad_hdr:
            fo.write(b"\x00" * pad_hdr)
        # 3. Stream tensor payloads with exact alignment padding
        written_rel = 0
        for name, from_donor, src_abs, nbytes, new_rel, _tid in plan:
            pad = new_rel - written_rel
            if pad:
                fo.write(b"\x00" * pad)
                written_rel += pad
            copy_range(fd if from_donor else fb, fo, src_abs, nbytes)
            written_rel += nbytes
    os.replace(tmp_path, out_path)

    # Read back and verify!
    ho = read_gguf_header(out_path)
    assert ho.file_size == final_size, f"file size mismatch: {ho.file_size} != {final_size}"
    assert ho.n_tensors == hb.n_tensors
    mo = ho.by_name()
    verified_cnt = 0
    if verify != "none":
        with open(base_path, "rb") as fb, open(donor_path, "rb") as fd, open(out_path, "rb") as fo:
            if verify == "all":
                assert sha256_slice(fb, 0, hb.kv_end_offset) == sha256_slice(fo, 0, ho.kv_end_offset), "KV header hash mismatch"
            for name, from_donor, src_abs, nbytes, _new_rel, tid in plan:
                to = mo[name]
                assert to.tid == tid and to.nbytes == nbytes, f"header mismatch on {name}"
                if verify == "all" or from_donor:
                    h_src = sha256_slice(fd if from_donor else fb, src_abs, nbytes)
                    h_out = sha256_slice(fo, ho.data_offset + to.rel_offset, to.nbytes)
                    if h_src != h_out:
                        raise RuntimeError(f"SHA-256 mismatch on {name}: {h_src} != {h_out}")
                    verified_cnt += 1

    dt = time.monotonic() - t0
    print(f"[ok] wrote {out_path} ({final_size/1024**3:.4f} GiB) | verified={verified_cnt} tensor(s) in {dt:.1f}s")
    return {"final_size": final_size, "delta_bytes": delta_bytes, "swapped": swap_names, "verified": verified_cnt, "secs": dt}


def main() -> None:
    root = Path("/Users/jake/src/open_src/inkling-compress/models")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(root / "p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf"))
    ap.add_argument("--donor", default=str(root / "p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensors", default="", help="Comma-separated exact tensor names to swap")
    ap.add_argument("--layers", default="", help="Layer indices/ranges, e.g. '6,10,14..17'")
    ap.add_argument("--kind", default="down", choices=["down", "gate_up", "both"])
    ap.add_argument("--max-gib", type=float, default=0.0, help="Optional hard file-size cap in GiB (default 0 = no cap)")
    ap.add_argument("--verify", default="swapped", choices=["none", "swapped", "all"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hb = read_gguf_header(args.base)
    names = expand_swap_names(
        set(hb.by_name().keys()),
        [x for x in args.tensors.split(",") if x.strip()],
        args.layers,
        args.kind,
    )
    if not names:
        raise SystemExit("Specify at least one tensor via --tensors or --layers")
    transplant(
        Path(args.base),
        Path(args.donor),
        Path(args.out),
        names,
        max_gib=args.max_gib,
        verify=args.verify,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
