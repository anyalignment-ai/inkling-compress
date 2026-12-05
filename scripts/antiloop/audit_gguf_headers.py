#!/usr/bin/env python3
"""Exhaustive GGUF tensor-type audit with ZERO unasserted 'other' bucket.

Implements Fable 5.2 / Astra 6.2 Rung 0a header audit: verifies exact quant types
of every single tensor role (experts, attention Q/K/V/O, routers, loop controllers,
depth-mix queries, conv/shortconv, norms, embeddings, output) and computes exact
byte headroom below 8.000 GiB plus per-tensor Q2_K -> Q3_K swap deltas.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_io import read_gguf_header

EIGHT_GIB = 8 * 1024 ** 3


def classify_tensor(name: str) -> str:
    if name in ("token_embd.weight",):
        return "tok_embd"
    if name in ("output.weight",):
        return "output_lmhead"
    if name in ("output_norm.weight", "token_embd_norm.weight", "output_res_query.weight", "output_res_query"):
        return "global_norm_or_mix"
    if re.search(r"output_.*(norm|query|bias|scale)", name):
        return "global_norm_or_mix"
    m = re.match(r"^blk\.\d+\.(.+)$", name)
    if not m:
        return f"UNCLASSIFIED:{name}"
    suf = m.group(1)
    if suf in ("ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"):
        return "moe_gate_up_exps"
    if suf == "ffn_down_exps.weight":
        return "moe_down_exps"
    if suf.endswith("exps.bias") or suf.endswith("exp_probs_b.bias") or "gate_inp" in suf or "router" in suf:
        return "moe_router"
    if suf in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
        return "dense_or_shared_ffn"
    if suf in ("attn_q.weight", "attn_k.weight", "attn_output.weight", "attn_gate.weight", "attn_qkv.weight"):
        return "attn_qko_gate"
    if suf == "attn_v.weight":
        return "attn_v"
    if suf in ("attn_rel.weight", "attn_rel_bias.weight", "attn_rel_clip.weight"):
        return "attn_rel_pos"
    if suf == "attn_sink_proj.weight":
        return "attn_sink"
    if suf == "attn_q_clip.weight":
        return "attn_q_clip"
    if "conv" in suf or "ssm" in suf or "shortconv" in suf:
        return "conv_or_state"
    if "loop" in suf or "ctrl" in suf or "msg_" in suf or "forget" in suf or "gain" in suf:
        return "loop_controller"
    if "res_query" in suf or "attn_res" in suf or "ffn_res" in suf:
        return "depth_res_query"
    if "norm" in suf or "scale" in suf or suf.endswith(".bias") or suf.endswith("_b"):
        return "norm_or_bias"
    return f"UNCLASSIFIED:{suf}"


def audit_model(path: Path) -> int:
    hdr = read_gguf_header(path)
    role_types: dict[str, Counter[str]] = defaultdict(Counter)
    role_bytes: dict[str, int] = defaultdict(int)
    unclassified: list[tuple[str, str]] = []
    for t in hdr.tensors:
        role = classify_tensor(t.name)
        if role.startswith("UNCLASSIFIED:"):
            unclassified.append((t.name, t.tname))
        role_types[role][t.tname] += 1
        role_bytes[role] += t.nbytes

    gib = hdr.file_size / (1024 ** 3)
    headroom_mib = (EIGHT_GIB - hdr.file_size) / (1024 ** 2)
    print(f"\n=== {path.name} ===")
    print(
        f"  size={hdr.file_size:,} B ({gib:.4f} GiB) | vs 8.000 GiB: {headroom_mib:+.2f} MiB | "
        f"tensors={hdr.n_tensors} | align={hdr.alignment} | data_off={hdr.data_offset:,}"
    )
    for role in sorted(role_types):
        mb = role_bytes[role] / (1024 ** 2)
        types_s = ", ".join(f"{k}:{v}" for k, v in sorted(role_types[role].items()))
        print(f"  {role:24s} {mb:8.2f} MiB  [{types_s}]")
    if unclassified:
        print(f"  [!] UNCLASSIFIED TENSORS ({len(unclassified)}): {unclassified[:10]}")
    return len(unclassified)


def compare_swap_deltas(q2_path: Path, q3_path: Path) -> None:
    h2 = read_gguf_header(q2_path)
    h3 = read_gguf_header(q3_path)
    m2, m3 = h2.by_name(), h3.by_name()
    headroom = EIGHT_GIB - h2.file_size
    print(f"\n=== Q2_K -> Q3_K SWAP BUDGET ({q2_path.name} <- {q3_path.name}) ===")
    print(f"  Champion size : {h2.file_size:,} B ({h2.file_size / 1024**3:.4f} GiB)")
    print(f"  8.000 GiB cap : {EIGHT_GIB:,} B")
    print(f"  Exact headroom: {headroom:,} B ({headroom / 1024**2:.2f} MiB)")
    deltas_gu, deltas_dn = set(), set()
    for name, t2 in m2.items():
        if name not in m3:
            print(f"  [!] missing in q3: {name}")
            continue
        t3 = m3[name]
        if t2.tid != t3.tid:
            d = t3.nbytes - t2.nbytes
            if "down_exps" in name:
                deltas_dn.add((t2.tname, t3.tname, d))
            elif "exps" in name:
                deltas_gu.add((t2.tname, t3.tname, d))
            else:
                print(f"  non-expert type diff: {name}: {t2.tname} -> {t3.tname} ({d:+,} B)")
    for label, s in [("moe_gate_up_exps", deltas_gu), ("moe_down_exps", deltas_dn)]:
        for a, b, d in sorted(s):
            max_cnt = headroom // d if d > 0 else 0
            print(f"  {label:18s}: {a} -> {b} | delta={d:,} B ({d / 1024**2:.2f} MiB/layer) | max under 8 GiB = {max_cnt}")
    if len(deltas_gu) == 1 and len(deltas_dn) == 1:
        full_layer = next(iter(deltas_gu))[2] + next(iter(deltas_dn))[2]
        print(f"  full layer (gu+dn): delta={full_layer:,} B ({full_layer / 1024**2:.2f} MiB/layer) | max under 8 GiB = {headroom // full_layer}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="GGUF paths (defaults to local Inkling-2-Mini builds)")
    args = ap.parse_args()
    root = Path("/Users/jake/src/open_src/inkling-compress/models")
    lm = Path("/Users/jake/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF")
    paths = [Path(x) for x in args.models] if args.models else [
        lm / "Inkling-2-Mini-Q8_0.gguf",
        lm / "Inkling-2-Mini-Q4_K_M.gguf",
        root / "p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf",
        root / "p2_c2_96e_ff1024-imatrix_q3k.gguf",
        root / "p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf",
        root / "zs_128e_ff1024-imatrix_q2k.gguf",
        root / "qad_128e_ff1024_q2k-erisinky_q2k.gguf",
        root / "qad_128e_ff1024_q2k-imatrix_q2k.gguf",
        root / "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
        root / "unsloth-Inkling-2-Mini-UD-Q2_K_XL.gguf",
    ]
    total_unclassified = 0
    for p in paths:
        if p.exists():
            total_unclassified += audit_model(p)
        else:
            print(f"\n[skip missing] {p}")
    if total_unclassified:
        print(f"\n[FAIL] {total_unclassified} unclassified tensor(s) across audited models!", file=sys.stderr)
        sys.exit(2)
    q2 = root / "p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf"
    q3 = root / "p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf"
    if q2.exists() and q3.exists():
        compare_swap_deltas(q2, q3)


if __name__ == "__main__":
    main()
