#!/usr/bin/env python3
"""Paired Base (--no-ikv) vs Precomputed .ikv (--kv-bits 4) SWE-bench runner supporting BOTH
SWE-bench Verified (Django, SymPy, etc., native arm64) and SWE-bench Multilingual
(Tokio Rust, Redis C, Prometheus Go, etc., x86_64 under Colima Rosetta).
Uses inkling-ikv-bench (erisinky-compress v0.2.1) + Docker-exec bridge + official pristine verifiers."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

INKLING_IKV_BIN = "/Users/jake/src/open_src/inkling-ikv-bench/target/release/inkling-ikv"
DOCKER_BIN = "/usr/local/bin/docker"
DOCKER_CONTEXT = "colima-deepswe"
RESULTS_ROOT = Path("/Users/jake/src/open_src/inkling-compress/results/swebench_ikv")
WORK_ROOT = Path("/Users/jake/.cache/swebench_ikv_work")
SHADOW_ROOT = Path("/Users/jake/.cache/swebench_ikv_shadow")

MODELS = {
    "vanilla_q8_0": {
        "label": "Vanilla Q8_0 (25.91 GiB, llama-server)",
        "path": "/Users/jake/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf",
    },
    "stock_q4km": {
        "label": "Stock Q4_K_M (16.28 GiB)",
        "path": "/Users/jake/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf",
    },
    "champion_q2k": {
        "label": "Champion Q2_K (7.74 GiB)",
        "path": "/Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q2k.gguf",
    },
    "healed_q3k": {
        "label": "Healed Q3_K (9.80 GiB)",
        "path": "/Users/jake/src/open_src/inkling-compress/models/p2_c1b_128e_ff1024_exp-imatrix_q3k.gguf",
    },
}

REPO_SLUGS = {
    "django/django": "django",
    "tokio-rs/tokio": "tokio",
    "redis/redis": "redis",
    "prometheus/prometheus": "prometheus",
    "sympy/sympy": "sympy",
}

REPO_TEST_HINTS = {
    "django/django": "Run relevant tests with `python tests/runtests.py --settings=test_sqlite <app_or_module>`.",
    "sympy/sympy": "Run relevant tests with `pytest <path/to/test_file.py>` or `python bin/test <path/to/test_file.py>`.",
    "tokio-rs/tokio": "Run relevant tests with `cargo test --package tokio --features full <test_filter>`.",
    "redis/redis": "Build with `make -j4` and run relevant tests with `TERM=dumb ./runtest --single <unit/test_name>`.",
    "prometheus/prometheus": "Run relevant tests with `go test -v ./<pkg> -run <TestRegex>`.",
}

REPO_EXEC_PREFIX = {
    "django/django": "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed\n",
    "sympy/sympy": "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed\n",
}


def docker_cmd(*args):
    return [DOCKER_BIN, "--context", DOCKER_CONTEXT, *args]


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, text=True, errors="replace", capture_output=True, **kwargs)


def swebench_image_for(task: dict) -> str:
    if task.get("image"):
        return task["image"]
    iid = task["instance_id"]
    owner, rest = iid.split("__", 1)
    return f"swebench/sweb.eval.arm64.{owner}_1776_{rest}:latest"


def platform_args_for(image: str) -> list[str]:
    return ["--platform", "linux/amd64"] if ".x86_64." in image else []


def ensure_image(image: str):
    chk = run_cmd(docker_cmd("image", "inspect", image))
    if chk.returncode == 0:
        return
    print(f"[docker] pulling {image}...", flush=True)
    res = subprocess.run(docker_cmd("pull", *platform_args_for(image), image))
    if res.returncode != 0:
        raise RuntimeError(f"failed to pull {image}")


def _extract_test_section(log: str) -> str:
    start_marker = ">>>>> Start Test Output"
    end_marker = ">>>>> End Test Output"
    if start_marker in log:
        log = log.split(start_marker, 1)[1]
    if end_marker in log:
        log = log.split(end_marker, 1)[0]
    return log


def parse_log_django(log: str) -> dict[str, str]:
    statuses = {}
    pat_header = re.compile(r"^(\S+\s+\([^)]+\))\s*$")
    pat_result = re.compile(r"^(.*?)\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*|expected failure|unexpected success)\s*$")
    pending_test = None
    for line in log.splitlines():
        m_res = pat_result.match(line)
        if m_res:
            label = m_res.group(1).strip()
            status = m_res.group(2).split()[0]
            if label:
                statuses[label] = status
            if pending_test is not None:
                statuses[pending_test] = status
                pending_test = None
            continue
        m_hdr = pat_header.match(line)
        if m_hdr:
            pending_test = m_hdr.group(1).strip()
        else:
            pending_test = None
    return statuses


def parse_log_sympy(log: str) -> dict[str, str]:
    statuses = {}
    # bin/test --verbose emits: `test_foo ok` (and last test in a file ends with `[OK]`/`[FAIL]` on same line!)
    pat_bintest = re.compile(r"^(test_\S+)\s+(ok|F|E|s|X|f)(?:\s+\[(?:OK|FAIL)\])?\s*$")
    # pytest -rA emits: `PASSED path::test_foo`
    pat_pytest = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED)\s+(\S+)")
    for line in _extract_test_section(log).splitlines():
        s = line.strip()
        m = pat_bintest.match(s)
        if m:
            statuses[m.group(1)] = "ok" if m.group(2) == "ok" else m.group(2)
            continue
        mp = pat_pytest.match(s)
        if mp:
            st = "ok" if mp.group(1) == "PASSED" else mp.group(1)
            full = mp.group(2)
            statuses[full] = st
            statuses[full.split("::")[-1]] = st
    return statuses


def parse_log_cargo(log: str) -> dict[str, str]:
    statuses = {}
    pat = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)")
    for line in _extract_test_section(log).splitlines():
        m = pat.match(line.strip())
        if m:
            statuses[m.group(1)] = m.group(2)
    return statuses


def parse_log_gotest(log: str) -> dict[str, str]:
    statuses = {}
    pat = re.compile(r"^---\s+(PASS|FAIL|SKIP):\s+(\S+)\s+\(")
    for line in _extract_test_section(log).splitlines():
        m = pat.match(line.strip())
        if m:
            statuses[m.group(2)] = "ok" if m.group(1) == "PASS" else m.group(1)
    return statuses


def parse_log_redis(log: str) -> dict[str, str]:
    statuses = {}
    # Redis runtest emits: `[ok]: Test name (123 ms)` or `[err]: Test name in ...`
    pat_ok = re.compile(r"^\[ok\]:\s+(.+?)(?:\s+\(\d+\s*ms\))?\s*$")
    pat_err = re.compile(r"^\[(err|fail)\]:\s+(.+?)(?:\s+in\s+.*)?\s*$")
    for line in _extract_test_section(log).splitlines():
        s = line.strip()
        m = pat_ok.match(s)
        if m:
            statuses[m.group(1).strip()] = "ok"
            continue
        me = pat_err.match(s)
        if me:
            statuses[me.group(2).strip()] = "FAIL"
    return statuses


def parse_test_log(task: dict, log: str) -> dict[str, str]:
    parser = task.get("log_parser") or ""
    repo = task.get("repo") or ""
    if parser == "parse_log_cargo":
        return parse_log_cargo(log)
    if parser == "parse_log_gotest":
        return parse_log_gotest(log)
    if parser == "parse_log_redis":
        return parse_log_redis(log)
    if parser == "parse_log_sympy" or repo == "sympy/sympy":
        return parse_log_sympy(log)
    return parse_log_django(log)


def extract_django_test_modules(test_patch: str) -> list[str]:
    files = re.findall(r"diff --git a/(\S+) b/(\S+)", test_patch)
    directives = []
    for _, bpath in files:
        if not bpath.startswith("tests/") or not bpath.endswith(".py"):
            continue
        rel = bpath[len("tests/"):]
        if rel.endswith("/__init__.py"):
            continue
        mod = rel[:-3].replace("/", ".")
        if mod not in directives:
            directives.append(mod)
    return directives


def extract_patch_test_files(test_patch: str) -> list[str]:
    files = re.findall(r"diff --git a/(\S+) b/(\S+)", test_patch)
    out = []
    for _, bpath in files:
        if bpath.endswith(".py") and bpath not in out:
            out.append(bpath)
    return out


def verify_patch_official(task: dict, image: str, patch_text: str, out_dir: Path) -> dict:
    """Apply model.patch inside a fresh pristine official SWE-bench container and run official eval."""
    f2p = json.loads(task["FAIL_TO_PASS"]) if isinstance(task["FAIL_TO_PASS"], str) else list(task["FAIL_TO_PASS"])
    p2p = json.loads(task["PASS_TO_PASS"]) if isinstance(task["PASS_TO_PASS"], str) else list(task["PASS_TO_PASS"])

    if not patch_text.strip():
        return {
            "resolved": False,
            "patch_applied": False,
            "reason": "empty_patch",
            "f2p_passed": 0,
            "f2p_total": len(f2p),
            "p2p_passed": len(p2p),
            "p2p_total": len(p2p),
        }

    verify_dir = out_dir / "verify_tmp"
    verify_dir.mkdir(parents=True, exist_ok=True)
    (verify_dir / "model.patch").write_text(patch_text)

    if task.get("eval_script"):
        # SWE-bench Multilingual: self-contained official eval_script!
        (verify_dir / "official_eval.sh").write_text(task["eval_script"])
        verify_script = """set -u
cd /testbed
git config --global --add safe.directory /testbed
if ! git apply -v /verify_in/model.patch; then
  echo "MODEL_PATCH_APPLY_FAILED"
  exit 91
fi
bash /verify_in/official_eval.sh 2>&1
"""
    elif task["repo"] == "sympy/sympy":
        (verify_dir / "test.patch").write_text(task["test_patch"])
        tfiles = " ".join(extract_patch_test_files(task["test_patch"]))
        base_commit = task["base_commit"]
        verify_script = f"""source /opt/miniconda3/etc/profile.d/conda.sh
conda activate testbed
set -u
cd /testbed
git config --global --add safe.directory /testbed
if ! git apply -v /verify_in/model.patch; then
  echo "MODEL_PATCH_APPLY_FAILED"
  exit 91
fi
git checkout {base_commit} -- {tfiles}
if ! git apply -v /verify_in/test.patch; then
  echo "TEST_PATCH_APPLY_FAILED"
  exit 92
fi
echo ">>>>> Start Test Output"
PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose {tfiles}
echo ">>>>> End Test Output"
"""
    else:
        (verify_dir / "test.patch").write_text(task["test_patch"])
        mods_str = " ".join(extract_django_test_modules(task["test_patch"]))
        tfiles = " ".join(extract_patch_test_files(task["test_patch"]))
        base_commit = task["base_commit"]
        reset_cmd = f"git checkout {base_commit} -- {tfiles}" if tfiles else ":"
        verify_script = f"""source /opt/miniconda3/etc/profile.d/conda.sh
conda activate testbed
set -u
cd /testbed
git config --global --add safe.directory /testbed
if ! git apply -v /verify_in/model.patch; then
  echo "MODEL_PATCH_APPLY_FAILED"
  exit 91
fi
{reset_cmd}
if ! git apply -v /verify_in/test.patch; then
  echo "TEST_PATCH_APPLY_FAILED"
  exit 92
fi
echo ">>>>> Start Test Output"
python tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 {mods_str}
echo ">>>>> End Test Output"
"""

    (verify_dir / "run_verify.sh").write_text(verify_script)
    vcname = f"verify_{task['instance_id'].replace('__', '_')}_{os.getpid()}".lower()
    run_cmd(docker_cmd("rm", "-f", vcname))
    timed_out_verify = False
    try:
        res = subprocess.run(
            docker_cmd(
                "run", "--rm", "--name", vcname,
                *platform_args_for(image),
                "-v", f"{verify_dir}:/verify_in:ro",
                image,
                "/bin/bash", "/verify_in/run_verify.sh",
            ),
            text=True,
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
        rc = res.returncode
        full_log = res.stdout or ""
    except subprocess.TimeoutExpired as exc:
        timed_out_verify = True
        rc = -9
        raw_out = exc.stdout or ""
        if isinstance(raw_out, bytes):
            raw_out = raw_out.decode("utf-8", errors="replace")
        full_log = raw_out + "\n=== VERIFIER TIMEOUT (900s) ===\n"
        run_cmd(docker_cmd("rm", "-f", vcname))
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)
    (out_dir / "verifier.log").write_text(full_log)

    if timed_out_verify:
        return {
            "resolved": False,
            "patch_applied": True,
            "reason": "verifier_timeout",
            "f2p_passed": 0,
            "f2p_total": len(f2p),
            "p2p_passed": 0,
            "p2p_total": len(p2p),
        }

    if rc == 91 or "MODEL_PATCH_APPLY_FAILED" in full_log:
        return {
            "resolved": False,
            "patch_applied": False,
            "reason": "patch_apply_failed",
            "f2p_passed": 0,
            "f2p_total": len(f2p),
            "p2p_passed": 0,
            "p2p_total": len(p2p),
        }

    if rc == 92 or "TEST_PATCH_APPLY_FAILED" in full_log:
        return {
            "resolved": False,
            "patch_applied": True,
            "reason": "test_patch_apply_failed",
            "f2p_passed": 0,
            "f2p_total": len(f2p),
            "p2p_passed": 0,
            "p2p_total": len(p2p),
        }

    parsed = parse_test_log(task, full_log)

    def test_passed(name: str) -> bool:
        if parsed.get(name) == "ok":
            return True
        # Match cargo module-qualified names (`foo::bar` vs `bar`) or Django/unittest suffixes
        for k, v in parsed.items():
            if v == "ok" and (k == name or k.endswith("::" + name)):
                return True
        return False

    f2p_ok = [t for t in f2p if test_passed(t)]
    p2p_ok = [t for t in p2p if test_passed(t)]
    resolved = (len(f2p_ok) == len(f2p) and len(f2p) > 0 and len(p2p_ok) == len(p2p))
    return {
        "resolved": resolved,
        "patch_applied": True,
        "reason": "ok" if resolved else "tests_failed",
        "f2p_passed": len(f2p_ok),
        "f2p_total": len(f2p),
        "p2p_passed": len(p2p_ok),
        "p2p_total": len(p2p),
        "f2p_missing": [t for t in f2p if t not in f2p_ok],
        "p2p_failed": [t for t in p2p if t not in p2p_ok][:10],
    }


def resolve_shadow_dir(task: dict, model_key: str, shadow_prefix: str) -> Path:
    if shadow_prefix == "auto":
        slug = REPO_SLUGS.get(task["repo"], task["repo"].split("/")[-1])
        cand = SHADOW_ROOT / f"polyglot_{slug}_{model_key}"
        if cand.exists():
            return cand
        return SHADOW_ROOT / f"{slug}_{model_key}"
    return SHADOW_ROOT / f"{shadow_prefix}_{model_key}"


def run_single_task(
    task: dict,
    model_key: str,
    mode: str,
    effort: float,
    max_tokens: int,
    timeout_secs: int,
    max_turns: int,
    ctx: int,
    shadow_prefix: str,
    run_dir: Path,
    extra_cli_flags: list[str] | None = None,
) -> dict:
    iid = task["instance_id"]
    repo = task["repo"]
    image = swebench_image_for(task)
    ensure_image(image)
    shadow_dir = resolve_shadow_dir(task, model_key, shadow_prefix)
    if mode == "ikv":
        if not shadow_dir.is_dir() or not any(shadow_dir.glob("*.ikv")):
            raise RuntimeError(
                f"Missing or empty .ikv shadow directory for {model_key} / {repo}: {shadow_dir}"
            )

    out_dir = run_dir / iid
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = WORK_ROOT / f"{run_dir.name}_{iid}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.parent.mkdir(parents=True, exist_ok=True)

    # Extract pristine /testbed from the official image onto host VirtioFS-mounted dir
    create_res = run_cmd(docker_cmd("create", *platform_args_for(image), image))
    if create_res.returncode != 0 or not create_res.stdout.strip():
        raise RuntimeError(f"docker create failed for {iid}: {create_res.stderr}")
    cid_tmp = create_res.stdout.strip()
    cp_res = run_cmd(docker_cmd("cp", f"{cid_tmp}:/testbed", str(workdir)))
    run_cmd(docker_cmd("rm", "-f", cid_tmp))
    if cp_res.returncode != 0:
        raise RuntimeError(f"docker cp failed for {iid}: {cp_res.stderr}")

    cname = f"ikv_swe_{run_dir.name}_{iid.replace('__', '_')}".lower()
    run_cmd(docker_cmd("rm", "-f", cname))
    start_res = run_cmd(
        docker_cmd(
            "run", "-d", "--name", cname,
            *platform_args_for(image),
            "-v", f"{workdir}:/testbed", "-w", "/testbed",
            image, "sleep", "infinity",
        )
    )
    if start_res.returncode != 0:
        raise RuntimeError(f"failed to start worker container {cname}: {start_res.stderr}")

    test_hint = REPO_TEST_HINTS.get(repo, "Run the repository's relevant unit tests to verify your fix.")
    prompt_text = (
        f"You are solving a real bug in the `{repo}` repository (checked out at `/testbed` in your workspace).\n\n"
        f"## Issue Description\n\n{task['problem_statement']}\n\n"
        f"## Instructions\n"
        f"1. Investigate the codebase using `search_files`, `read_file`, and `run_command` to locate the root cause.\n"
        f"2. Implement a clean, minimal fix directly in the repository files using `edit_file`.\n"
        f"3. {test_hint}\n"
        f"4. Do NOT leave temporary scratch files in the repository. When done, give a brief summary of your fix.\n"
    )
    prompt_file = out_dir / "prompt.txt"
    prompt_file.write_text(prompt_text)

    cmd = [
        INKLING_IKV_BIN, "tui", "--plain",
        "--dir", str(workdir),
        "--sparse", "-c", str(ctx),
        "--pool-bits", "4",
        "--effort", str(effort),
        "--temp", "1.0",
        "-n", str(max_tokens),
        "-m", MODELS[model_key]["path"],
    ]
    if mode == "base":
        # Put base transcripts outside /testbed so `.shadow-ikv/` never pollutes grep or git status!
        base_shadow = out_dir / "base_shadow"
        base_shadow.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--no-ikv", "--shadow", str(base_shadow)])
    elif mode == "ikv":
        cmd.extend(["--shadow", str(shadow_dir), "--kv-bits", "4", "--no-shadow"])
    else:
        raise ValueError(f"unknown mode {mode}")
    if extra_cli_flags:
        cmd.extend(extra_cli_flags)

    env = os.environ.copy()
    env.update({
        "INK_DOCKER_CONTAINER": cname,
        "INK_DOCKER_CONTEXT": DOCKER_CONTEXT,
        "INK_DOCKER_WORKDIR": "/testbed",
        "INK_DOCKER_EXEC_PREFIX": REPO_EXEC_PREFIX.get(repo, ""),
        "INK_AUTO_APPROVE": "1",
        "INK_SHARED_SHADOW": "1",
        "INK_PROMPT_FILE": str(prompt_file),
        "INK_TIMEOUT_SECS": str(timeout_secs),
        "INK_CMD_TIMEOUT_SECS": "240",
        "INK_MAX_TOOL_TURNS": str(max_turns),
    })

    print(f"\n[run] {model_key} | {mode} | {iid} (effort={effort}, shadow={shadow_dir.name})", flush=True)
    log_path = out_dir / "agent.log"
    t0 = time.monotonic()
    try:
        with open(log_path, "w") as log_f:
            proc = subprocess.run(
                cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, timeout=timeout_secs + 120
            )
            exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        with open(log_path, "a") as log_f:
            log_f.write("\n=== SUBPROCESS TIMEOUT ===\n")
        exit_code = -1
    finally:
        run_cmd(docker_cmd("rm", "-f", cname))

    wall_total = time.monotonic() - t0
    agent_log = log_path.read_text(errors="replace")

    metrics = {}
    for line in agent_log.splitlines():
        if line.startswith("INK_BENCH_METRICS="):
            try:
                metrics = json.loads(line[len("INK_BENCH_METRICS="):])
            except Exception:
                pass

    try:
        diff_res = run_cmd(["git", "-C", str(workdir), "-c", "core.fileMode=false", "diff", "HEAD"])
        patch_text = diff_res.stdout
        (out_dir / "model.patch").write_text(patch_text)
        verdict = verify_patch_official(task, image, patch_text, out_dir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    result = {
        "instance_id": iid,
        "repo": repo,
        "difficulty": task.get("difficulty"),
        "model_key": model_key,
        "mode": mode,
        "effort": effort,
        "exit_code": exit_code,
        "wall_total_secs": round(wall_total, 2),
        "patch_bytes": len(patch_text.encode("utf-8")),
        "metrics": metrics,
        "verdict": verdict,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    status_str = "RESOLVED" if verdict["resolved"] else f"FAIL ({verdict['f2p_passed']}/{verdict['f2p_total']} F2P, {verdict['reason']})"
    print(
        f"[done] {model_key} | {mode} | {iid} => {status_str} | "
        f"wall={wall_total:.1f}s | turns={metrics.get('tool_turns','?')} | "
        f"naive={metrics.get('naive_tok','?')} prefill={metrics.get('prefilled_tok','?')} "
        f"ikv_skip={metrics.get('skipped_pct',0):.1f}% | patch={result['patch_bytes']}B",
        flush=True,
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(RESULTS_ROOT / "polyglot_systems_12.json"))
    ap.add_argument("--engine", default="erisinky", choices=["erisinky", "llama-server"])
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--model-path", default="", help="Optional override GGUF path")
    ap.add_argument("--mode", default="ikv", choices=["base", "ikv"])
    ap.add_argument("--tasks", default="", help="Comma-separated instance_ids (empty = first --limit)")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--effort", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=24576, help="Max generated tokens per turn (-n)")
    ap.add_argument("--reasoning-budget", type=int, default=-1, help="llama-server thinking cap per turn (-1 = unrestricted)")
    ap.add_argument("--port", type=int, default=18082, help="llama-server localhost port")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--shadow-name", default="auto")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--fast", action="store_true", help="Pass --fast (DSpark + --turbo ws3p + L17-Coda 5.0)")
    ap.add_argument("--spec", action="store_true", help="Enable DSpark speculative decoding")
    ap.add_argument("--dspark", default="", help="Explicit DSpark mtp.safetensors path (implies --spec)")
    ap.add_argument("--dspark-bf16", action="store_true", help="Keep DSpark weights in BF16")
    ap.add_argument("--turbo", default="", help="Turbo preset: lossless | ws3p | safe")
    ap.add_argument("--spec-k", type=int, default=0, help="Speculative draft K (0 = AdaptiveK)")
    ap.add_argument("--think-compress", type=float, default=0.0, help="L17 thinking-only steering scale (e.g. 5.0)")
    ap.add_argument("--think-compress-dir", default="", help="Optional override L17 vector path")
    ap.add_argument("--think-compress-all-pass", action="store_true", help="Steer all passes instead of L17-Coda")
    ap.add_argument("--no-resume", action="store_true", help="Re-run tasks even if result.json already exists")
    args = ap.parse_args()

    model_path = args.model_path or MODELS[args.model]["path"]
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"GGUF not found: {model_path}")

    if args.engine == "llama-server":
        # Delegate seamlessly to run_swebench_llama.py (same tools, prompt, verifier, schema)
        llama_script = Path(__file__).resolve().parent / "run_swebench_llama.py"
        cmd = [
            sys.executable, str(llama_script),
            "--dataset", args.dataset,
            "--model-path", model_path,
            "--model-tag", args.model,
            "--port", str(args.port),
            "--effort", str(args.effort),
            "--max-tokens", str(args.max_tokens),
            "--reasoning-budget", str(args.reasoning_budget),
            "--ctx", str(min(args.ctx, 131072)),
            "--timeout", str(args.timeout),
            "--max-turns", str(args.max_turns),
            "--limit", str(args.limit),
        ]
        if args.tasks:
            cmd.extend(["--tasks", args.tasks])
        if args.run_name:
            cmd.extend(["--run-name", args.run_name])
        if args.no_resume:
            cmd.append("--no-resume")
        sys.exit(subprocess.call(cmd))

    if args.model_path:
        MODELS[args.model]["path"] = model_path

    all_tasks = json.loads(Path(args.dataset).read_text())
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        by_id = {t["instance_id"]: t for t in all_tasks}
        tasks = [by_id[i] for i in wanted]
    else:
        tasks = all_tasks[: args.limit]

    extra_cli_flags: list[str] = []
    if args.fast:
        extra_cli_flags.append("--fast")
    if args.spec:
        extra_cli_flags.append("--spec")
    if args.dspark:
        extra_cli_flags.extend(["--dspark", args.dspark])
    if args.dspark_bf16:
        extra_cli_flags.append("--dspark-bf16")
    if args.turbo:
        extra_cli_flags.extend(["--turbo", args.turbo])
    if args.spec_k > 0:
        extra_cli_flags.extend(["--spec-k", str(args.spec_k)])
    if abs(args.think_compress) > 1e-6:
        extra_cli_flags.extend(["--think-compress", str(args.think_compress)])
    if args.think_compress_dir:
        extra_cli_flags.extend(["--think-compress-dir", args.think_compress_dir])
    if args.think_compress_all_pass:
        extra_cli_flags.append("--think-compress-all-pass")

    suffix_parts = []
    if args.fast:
        suffix_parts.append("fast")
    else:
        if args.turbo:
            suffix_parts.append(f"turbo_{args.turbo}")
        elif args.spec or args.dspark:
            suffix_parts.append("spec")
        if abs(args.think_compress) > 1e-6:
            tc_str = f"{args.think_compress:g}".replace(".", "p")
            suffix_parts.append(f"l17_{tc_str}")
    auto_suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
    run_tag = args.run_name or f"polyglot_{args.model}_{args.mode}_e{int(round(args.effort*10))}{auto_suffix}"
    run_dir = RESULTS_ROOT / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for task in tasks:
        res_file = run_dir / task["instance_id"] / "result.json"
        if not args.no_resume and res_file.exists():
            prev = json.loads(res_file.read_text())
            print(f"[resume] skipping completed {task['instance_id']} (resolved={prev.get('verdict', {}).get('resolved')})", flush=True)
            results.append(prev)
            continue
        res = run_single_task(
            task=task,
            model_key=args.model,
            mode=args.mode,
            effort=args.effort,
            max_tokens=args.max_tokens,
            timeout_secs=args.timeout,
            max_turns=args.max_turns,
            ctx=args.ctx,
            shadow_prefix=args.shadow_name,
            run_dir=run_dir,
            extra_cli_flags=extra_cli_flags,
        )
        results.append(res)

    # Merge all completed result.json files in run_dir (never truncate earlier tasks on partial --tasks runs!)
    order_idx = {t["instance_id"]: idx for idx, t in enumerate(all_tasks)}
    all_saved = []
    for rp in sorted(run_dir.glob("*/result.json")):
        all_saved.append(json.loads(rp.read_text()))
    all_saved.sort(key=lambda r: order_idx.get(r["instance_id"], 999999))
    (run_dir / "summary.json").write_text(json.dumps(all_saved, indent=2))
    n_res = sum(1 for r in results if r["verdict"]["resolved"])
    print(f"\n=== SUMMARY {run_tag}: {n_res}/{len(results)} RESOLVED ({100*n_res/max(1,len(results)):.1f}%) [run_dir total: {sum(1 for r in all_saved if r['verdict']['resolved'])}/{len(all_saved)}] ===", flush=True)


if __name__ == "__main__":
    main()
