#!/usr/bin/env python3
"""Precompute content-addressed .ikv cartridges (>=4 KiB source files) for
polyglot_systems_12.json (tokio, redis, prometheus, sympy) directly from exact git base_commits.
100% resumable: already-packed <fnv1a>.ikv files are skipped cleanly as CACHED."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

INKLING_IKV_BIN = "/Users/jake/src/open_src/inkling-ikv-bench/target/release/inkling-ikv"
DATASET_PATH = Path("/Users/jake/src/open_src/inkling-compress/results/swebench_ikv/polyglot_systems_12.json")
GIT_ROOT = Path("/Users/jake/.cache/swebench_ikv_git")
SHADOW_ROOT = Path("/Users/jake/.cache/swebench_ikv_shadow")

MODELS = {
    "champion_q2k": "/Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf",
    "stock_q4km": "/Users/jake/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf",
    "healed_q3k": "/Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf",
}

# Source extensions and excluded directory names per repo (zero test-file leakage)
REPO_SOURCE_RULES = {
    "tokio-rs/tokio": {
        "slug": "tokio",
        "exts": {".rs"},
        "skip_dirs": {"tests", "benches", "examples", "target", ".git"},
    },
    "redis/redis": {
        "slug": "redis",
        "exts": {".c", ".h"},
        "skip_dirs": {"tests", "deps", "utils", ".git"},
    },
    "prometheus/prometheus": {
        "slug": "prometheus",
        "exts": {".go"},
        "skip_dirs": {"vendor", "web", "documentation", "docs", "scripts", ".git"},
        "skip_suffixes": ("_test.go",),
    },
    "sympy/sympy": {
        "slug": "sympy",
        "exts": {".py"},
        "skip_dirs": {"tests", "doc", "examples", "bin", "release", ".git"},
        "include_roots": ("sympy",),
    },
}


def run(cmd, cwd=None, check=True):
    return subprocess.run(cmd, cwd=cwd, text=True, check=check)


def ensure_repo_with_commits(repo: str, commits: list[str]) -> Path:
    slug = REPO_SOURCE_RULES[repo]["slug"]
    rdir = GIT_ROOT / slug
    rdir.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    if not (rdir / ".git").exists():
        print(f"[git] cloning {repo} (blobless filter for speed)...", flush=True)
        run(["git", "clone", "--filter=blob:none", "--no-checkout", url, str(rdir)])
    for c in commits:
        chk = subprocess.run(["git", "-C", str(rdir), "cat-file", "-e", f"{c}^{{commit}}"], capture_output=True)
        if chk.returncode != 0:
            print(f"[git] fetching commit {c[:10]} for {repo}...", flush=True)
            run(["git", "-C", str(rdir), "fetch", "--depth=1", "origin", c])
    return rdir


def collect_source_files(rdir: Path, repo: str, min_bytes: int, max_bytes: int = 512 * 1024) -> list[str]:
    rules = REPO_SOURCE_RULES[repo]
    exts = rules["exts"]
    skip_dirs = rules["skip_dirs"]
    skip_suffixes = rules.get("skip_suffixes", ())
    include_roots = rules.get("include_roots")

    roots = [rdir / r for r in include_roots] if include_roots else [rdir]
    out = []
    for root in roots:
        if not root.exists():
            continue
        for dp, dnames, fnames in os.walk(root):
            dnames[:] = sorted(d for d in dnames if d not in skip_dirs and not d.startswith("."))
            for fn in sorted(fnames):
                if fn.startswith("."):
                    continue
                if skip_suffixes and any(fn.endswith(sfx) for sfx in skip_suffixes):
                    continue
                if Path(fn).suffix not in exts:
                    continue
                p = Path(dp) / fn
                if p.is_symlink() or not p.is_file():
                    continue
                sz = p.stat().st_size
                if min_bytes <= sz <= max_bytes:
                    out.append(str(p.relative_to(rdir)))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="champion_q2k,stock_q4km", help="Comma-separated model keys")
    ap.add_argument("--repos", default="", help="Optional comma-separated repo slugs (tokio,redis,prometheus,sympy)")
    ap.add_argument("--min-bytes", type=int, default=4096, help="Minimum file size in bytes (default 4096)")
    ap.add_argument("--kv-bits", type=int, default=4)
    args = ap.parse_args()

    tasks = json.loads(DATASET_PATH.read_text())
    by_repo = defaultdict(list)
    for t in tasks:
        by_repo[t["repo"]].append(t)

    wanted_slugs = {s.strip() for s in args.repos.split(",") if s.strip()} if args.repos else None
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]

    # First ensure all repos and commits are fetched
    repo_dirs = {}
    for repo, rtasks in by_repo.items():
        slug = REPO_SOURCE_RULES[repo]["slug"]
        if wanted_slugs and slug not in wanted_slugs:
            continue
        commits = sorted({t["base_commit"] for t in rtasks})
        repo_dirs[repo] = (ensure_repo_with_commits(repo, commits), commits)

    for mkey in model_keys:
        mpath = MODELS[mkey]
        print(f"\n================ PACKING MODEL: {mkey} ================", flush=True)
        for repo, (rdir, commits) in repo_dirs.items():
            slug = REPO_SOURCE_RULES[repo]["slug"]
            shadow_dir = SHADOW_ROOT / f"polyglot_{slug}_{mkey}"
            shadow_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            for idx, commit in enumerate(commits, 1):
                print(f"\n[pack] {mkey} | {repo} ({idx}/{len(commits)} commit {commit[:10]})", flush=True)
                run(["git", "-C", str(rdir), "checkout", "--force", commit])
                files = collect_source_files(rdir, repo, min_bytes=args.min_bytes)
                list_path = Path(f"/tmp/pack_{slug}_{mkey}_{commit[:10]}.txt")
                list_path.write_text("\n".join(files) + "\n")
                print(f"[pack] {len(files)} source files (>={args.min_bytes}B) -> {shadow_dir}", flush=True)
                if not files:
                    continue
                proc = subprocess.run(
                    [
                        INKLING_IKV_BIN, "pack-list",
                        "--dir", str(rdir),
                        "--shadow", str(shadow_dir),
                        "-i", str(list_path),
                        "--kv-bits", str(args.kv_bits),
                        "-m", mpath,
                    ],
                    text=True,
                    capture_output=True,
                )
                packed = sum(1 for ln in proc.stdout.splitlines() if ln.startswith("PACKED\t"))
                cached = sum(1 for ln in proc.stdout.splitlines() if ln.startswith("CACHED\t"))
                last_prog = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROGRESS\t")]
                tail_line = last_prog[-1] if last_prog else f"rc={proc.returncode}"
                print(f"[pack] {slug}@{commit[:10]}: packed={packed}, cached={cached} | {tail_line}", flush=True)
                if proc.returncode != 0:
                    print(f"[pack] WARNING rc={proc.returncode} stderr={proc.stderr[-400:]}", flush=True)
            du = subprocess.run(["du", "-sh", str(shadow_dir)], text=True, capture_output=True).stdout.strip()
            print(f"[pack] DONE {mkey} | {slug} in {time.monotonic()-t0:.1f}s | disk: {du}", flush=True)


if __name__ == "__main__":
    main()
