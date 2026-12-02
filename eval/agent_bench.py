#!/usr/bin/env python3
"""16-Task Multi-Turn Stateful Coding Agent Benchmark (Sandboxed Tool Loop + Deterministic Test Grader).

Tests real agentic software engineering behaviors:
- Exploring a multi-file repo with `list_files`, `read_file`, `grep`
- Diagnosing bugs from failing unit tests via `run_tests`
- Applying targeted fixes via `edit_file` or `write_file`
- Iterating on test errors (error recovery!)
- Strict JSON tool-call formatting and multi-step reasoning
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class AgentTask:
    task_id: str
    category: str
    prompt: str
    files: dict[str, str]
    test_file: str
    test_code: str
    max_turns: int = 8


def get_agent_tasks() -> list[AgentTask]:
    """16 self-contained multi-file Python engineering tasks graded by real execution."""
    return [
        AgentTask(
            task_id="agent_01_lru_ttl",
            category="bugfix",
            prompt="The TTL LRU cache in `cache.py` is failing tests in `test_cache.py`. Inspect the repo, diagnose the bugs, fix `cache.py`, and verify all tests pass.",
            files={
                "cache.py": textwrap.dedent("""\
                    from collections import OrderedDict

                    class TTLCache:
                        def __init__(self, capacity: int, clock=None):
                            self.capacity = capacity
                            self.clock = clock or (lambda: 0.0)
                            self.data = OrderedDict()

                        def set(self, key, value, ttl: float):
                            now = self.clock()
                            if key in self.data:
                                self.data[key] = (value, now + ttl)
                                return
                            if len(self.data) >= self.capacity:
                                self.data.popitem(last=True)
                            self.data[key] = (value, now + ttl)

                        def get(self, key, default=None):
                            if key not in self.data:
                                return default
                            val, exp = self.data[key]
                            if self.clock() > exp:
                                del self.data[key]
                                return default
                            return val
                """),
            },
            test_file="test_cache.py",
            test_code=textwrap.dedent("""\
                from cache import TTLCache

                def test_lru_eviction_and_touch():
                    t = [0.0]
                    c = TTLCache(2, clock=lambda: t[0])
                    c.set("a", 1, ttl=10)
                    c.set("b", 2, ttl=10)
                    assert c.get("a") == 1  # a is now MRU, b is LRU
                    c.set("c", 3, ttl=10)   # should evict b, not a or c
                    assert c.get("a") == 1
                    assert c.get("b") is None
                    assert c.get("c") == 3

                def test_expired_does_not_evict_live():
                    t = [0.0]
                    c = TTLCache(2, clock=lambda: t[0])
                    c.set("a", 1, ttl=5)
                    c.set("b", 2, ttl=20)
                    t[0] = 5.0  # a expires at exp == now (boundary inclusive)
                    c.set("c", 3, ttl=20)  # should purge expired a instead of evicting b
                    assert c.get("a") is None
                    assert c.get("b") == 2
                    assert c.get("c") == 3

                def test_update_refreshes_recency():
                    t = [0.0]
                    c = TTLCache(2, clock=lambda: t[0])
                    c.set("a", 1, ttl=10)
                    c.set("b", 2, ttl=10)
                    c.set("a", 10, ttl=10)
                    c.set("c", 3, ttl=10)
                    assert c.get("a") == 10
                    assert c.get("b") is None

                if __name__ == "__main__":
                    test_lru_eviction_and_touch()
                    test_expired_does_not_evict_live()
                    test_update_refreshes_recency()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_02_interval_merge",
            category="bugfix",
            prompt="Fix the bugs in `intervals.py` (used by `scheduler.py`) so all tests in `test_scheduler.py` pass. Do not edit `test_scheduler.py`.",
            files={
                "intervals.py": textwrap.dedent("""\
                    def merge_intervals(intervals):
                        if not intervals:
                            return []
                        intervals.sort(key=lambda x: x[0])
                        out = [intervals[0]]
                        for s, e in intervals[1:]:
                            ps, pe = out[-1]
                            if s < pe:
                                out[-1] = (ps, e)
                            else:
                                out.append((s, e))
                        return out

                    def subtract_interval(intervals, cut):
                        cs, ce = cut
                        res = []
                        for s, e in intervals:
                            if e <= cs or s >= ce:
                                res.append((s, e))
                            else:
                                if s < cs:
                                    res.append((s, cs))
                                if e > ce:
                                    res.append((ce, e))
                        return res
                """),
                "scheduler.py": textwrap.dedent("""\
                    from intervals import merge_intervals, subtract_interval

                    def free_slots(day_start, day_end, busy, min_duration=1):
                        merged = merge_intervals(list(busy))
                        avail = [(day_start, day_end)]
                        for b in merged:
                            avail = subtract_interval(avail, b)
                        return [(s, e) for s, e in avail if (e - s) >= min_duration]
                """),
            },
            test_file="test_scheduler.py",
            test_code=textwrap.dedent("""\
                from intervals import merge_intervals
                from scheduler import free_slots

                def test_nested_and_touching():
                    assert merge_intervals([(1, 10), (2, 5), (10, 12)]) == [(1, 12)]
                    inp = [(5, 8), (1, 3)]
                    assert merge_intervals(inp) == [(1, 3), (5, 8)]
                    assert inp == [(5, 8), (1, 3)], "must not mutate caller list"

                def test_free_slots():
                    busy = [(9, 12), (10, 11), (12, 13), (15, 16)]
                    assert free_slots(8, 18, busy, min_duration=2) == [(13, 15), (16, 18)]
                    assert free_slots(8, 18, busy, min_duration=1) == [(8, 9), (13, 15), (16, 18)]

                if __name__ == "__main__":
                    test_nested_and_touching()
                    test_free_slots()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_03_expr_eval",
            category="feature",
            prompt="Extend `calc.py` to support unary minus, right-associative exponentiation (`**`), and parentheses while preserving operator precedence (`**` > unary `-` on right? Wait: follow Python precedence where `-2**2 == -4` and `2**-3 == 0.125`, `(-2)**2 == 4`). Verify with `test_calc.py`.",
            files={
                "calc.py": textwrap.dedent("""\
                    import re

                    TOKEN_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|(\\*{1,2}|[+\\-/()]))")

                    def evaluate(expr: str) -> float:
                        # TODO: replace broken stub with proper recursive descent parser (no eval())
                        raise NotImplementedError
                """),
            },
            test_file="test_calc.py",
            test_code=textwrap.dedent("""\
                import inspect
                import calc

                def test_no_builtin_eval():
                    src = inspect.getsource(calc)
                    assert "eval(" not in src and "exec(" not in src and "ast." not in src

                def test_precedence():
                    assert calc.evaluate("2 + 3 * 4") == 14
                    assert calc.evaluate("(2 + 3) * 4") == 20
                    assert calc.evaluate("2 ** 3 ** 2") == 512
                    assert calc.evaluate("-2 ** 2") == -4
                    assert calc.evaluate("(-2) ** 2") == 4
                    assert abs(calc.evaluate("2 ** -3") - 0.125) < 1e-9
                    assert calc.evaluate("--5 + -3") == 2
                    assert abs(calc.evaluate("10 - 3 - 2") - 5) < 1e-9
                    assert abs(calc.evaluate("24 / 6 / 2") - 2) < 1e-9

                if __name__ == "__main__":
                    test_no_builtin_eval()
                    test_precedence()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_04_topo_cycle",
            category="bugfix",
            prompt="Our build graph resolver in `graph.py` has bugs with cycle detection and deterministic tie-breaking. Inspect `graph.py` and `test_graph.py`, fix `graph.py`, and run tests.",
            files={
                "graph.py": textwrap.dedent("""\
                    def build_order(deps: dict[str, list[str]]) -> list[str]:
                        # deps[node] = list of prerequisites that must come BEFORE node
                        in_deg = {k: 0 for k in deps}
                        adj = {k: [] for k in deps}
                        for node, prereqs in deps.items():
                            for p in prereqs:
                                adj[p].append(node)
                                in_deg[node] += 1
                        q = [k for k, d in in_deg.items() if d == 0]
                        out = []
                        while q:
                            u = q.pop(0)
                            out.append(u)
                            for v in adj[u]:
                                in_deg[v] -= 1
                                if in_deg[v] == 0:
                                    q.append(v)
                        return out
                """),
            },
            test_file="test_graph.py",
            test_code=textwrap.dedent("""\
                from graph import build_order

                def test_lexicographic_order_and_implicit_nodes():
                    deps = {"c": ["b", "a"], "b": ["a"], "d": ["e"]}
                    # 'a' and 'e' are implicit prereqs not listed as keys; always pick lexicographically smallest ready node
                    assert build_order(deps) == ["a", "b", "c", "e", "d"]

                def test_duplicate_edges():
                    deps = {"b": ["a", "a"], "a": []}
                    assert build_order(deps) == ["a", "b"]

                def test_cycle_raises_value_error():
                    deps = {"a": ["b"], "b": ["c"], "c": ["a"]}
                    try:
                        build_order(deps)
                        assert False, "expected ValueError on cycle"
                    except ValueError:
                        pass

                if __name__ == "__main__":
                    test_lexicographic_order_and_implicit_nodes()
                    test_duplicate_edges()
                    test_cycle_raises_value_error()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_05_csv_parser",
            category="bugfix",
            prompt="Fix `minicsv.py` to handle quoted fields, escaped quotes (`\"\"`), embedded commas, and embedded newlines without using Python's `csv` module. Verify via `test_minicsv.py`.",
            files={
                "minicsv.py": textwrap.dedent("""\
                    def parse_csv(text: str) -> list[list[str]]:
                        rows = []
                        for line in text.splitlines():
                            rows.append(line.split(","))
                        return rows
                """),
            },
            test_file="test_minicsv.py",
            test_code=textwrap.dedent("""\
                import inspect
                import minicsv

                def test_no_stdlib_csv():
                    src = inspect.getsource(minicsv)
                    assert "import csv" not in src and "from csv" not in src

                def test_quoted_and_multiline():
                    data = 'a,"b,c","d""e"\\n1,"line1\\nline2",3\\n"",,'
                    assert minicsv.parse_csv(data) == [
                        ["a", "b,c", 'd"e'],
                        ["1", "line1\\nline2", "3"],
                        ["", "", ""],
                    ]

                def test_crlf_and_trailing_newline():
                    data = 'x,y\\r\\n"a\\r\\nb",z\\r\\n'
                    assert minicsv.parse_csv(data) == [["x", "y"], ["a\\r\\nb", "z"]]

                if __name__ == "__main__":
                    test_no_stdlib_csv()
                    test_quoted_and_multiline()
                    test_crlf_and_trailing_newline()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_06_multi_file_config",
            category="multifile",
            prompt="There is a cross-file bug between `defaults.py`, `loader.py`, and `validator.py` causing nested overrides to mutate shared defaults and skip env interpolation. Inspect all files, fix the root causes, and verify `test_config.py` passes.",
            files={
                "defaults.py": textwrap.dedent("""\
                    DEFAULT_CONFIG = {
                        "server": {"host": "127.0.0.1", "port": 8080, "tls": {"enabled": False, "cert": ""}},
                        "features": ["core"],
                    }
                """),
                "loader.py": textwrap.dedent("""\
                    import os
                    from defaults import DEFAULT_CONFIG

                    def deep_merge(base: dict, override: dict) -> dict:
                        out = dict(base)
                        for k, v in override.items():
                            if k in out and isinstance(out[k], dict) and isinstance(v, dict):
                                out[k].update(v)
                            else:
                                out[k] = v
                        return out

                    def load_config(override: dict, env: dict | None = None) -> dict:
                        merged = deep_merge(DEFAULT_CONFIG, override)
                        return merged
                """),
                "validator.py": textwrap.dedent("""\
                    import re

                    ENV_RE = re.compile(r"\\$\\{([A-Z0-9_]+)(?::-(.*?))?\\}")

                    def interpolate(obj, env: dict):
                        if isinstance(obj, str):
                            def repl(m):
                                key, default = m.group(1), m.group(2)
                                if key in env:
                                    return str(env[key])
                                if default is not None:
                                    return default
                                raise KeyError(f"Missing env var: {key}")
                            return ENV_RE.sub(repl, obj)
                        if isinstance(obj, dict):
                            return {k: interpolate(v, env) for k, v in obj.items()}
                        if isinstance(obj, list):
                            return [interpolate(x, env) for x in obj]
                        return obj
                """),
            },
            test_file="test_config.py",
            test_code=textwrap.dedent("""\
                from defaults import DEFAULT_CONFIG
                from loader import load_config

                def test_no_default_mutation():
                    c1 = load_config({"server": {"tls": {"enabled": True, "cert": "${CERT_PATH:-/etc/cert.pem}"}}}, env={})
                    assert c1["server"]["tls"]["enabled"] is True
                    assert c1["server"]["tls"]["cert"] == "/etc/cert.pem"
                    assert c1["server"]["port"] == 8080
                    assert DEFAULT_CONFIG["server"]["tls"]["enabled"] is False
                    assert DEFAULT_CONFIG["server"]["tls"]["cert"] == ""

                def test_env_override_and_list_isolation():
                    c1 = load_config({"server": {"host": "${HOST}"}, "features": ["core", "${EXTRA}"]}, env={"HOST": "0.0.0.0", "EXTRA": "metrics"})
                    assert c1["server"]["host"] == "0.0.0.0"
                    assert c1["features"] == ["core", "metrics"]
                    c2 = load_config({}, env={})
                    c2["features"].append("mutated")
                    assert DEFAULT_CONFIG["features"] == ["core"]

                if __name__ == "__main__":
                    test_no_default_mutation()
                    test_env_override_and_list_isolation()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_07_rate_limiter",
            category="bugfix",
            prompt="Fix the sliding-window log rate limiter in `ratelimit.py` so `test_ratelimit.py` passes.",
            files={
                "ratelimit.py": textwrap.dedent("""\
                    class SlidingWindowLimiter:
                        def __init__(self, max_requests: int, window_sec: float):
                            self.max_requests = max_requests
                            self.window_sec = window_sec
                            self.events = {}

                        def allow(self, client_id: str, now: float, cost: int = 1) -> bool:
                            ts = self.events.setdefault(client_id, [])
                            ts = [t for t in ts if now - t < self.window_sec]
                            if len(ts) + cost <= self.max_requests:
                                ts.append(now)
                                self.events[client_id] = ts
                                return True
                            return False
                """),
            },
            test_file="test_ratelimit.py",
            test_code=textwrap.dedent("""\
                from ratelimit import SlidingWindowLimiter

                def test_weighted_cost_and_eviction():
                    rl = SlidingWindowLimiter(5, 10.0)
                    assert rl.allow("u1", 0.0, cost=3) is True
                    assert rl.allow("u1", 1.0, cost=2) is True
                    assert rl.allow("u1", 2.0, cost=1) is False
                    assert rl.allow("u1", 10.0, cost=3) is True  # t=0.0 expired (now - t >= window)
                    assert rl.allow("u1", 10.5, cost=1) is False # 2 from t=1.0 + 3 from t=10.0 == 5
                    assert rl.allow("u1", 11.0, cost=2) is True  # t=1.0 expired

                def test_retry_after():
                    rl = SlidingWindowLimiter(2, 10.0)
                    assert rl.allow("u2", 1.0, cost=1) is True
                    assert rl.allow("u2", 4.0, cost=1) is True
                    assert rl.retry_after("u2", 5.0, cost=1) == 6.0  # t=1.0 expires at 11.0 -> 11-5=6
                    assert rl.retry_after("u2", 5.0, cost=2) == 9.0  # need both t=1 and t=4 to expire -> 14-5=9
                    assert rl.retry_after("u2", 15.0, cost=2) == 0.0

                if __name__ == "__main__":
                    test_weighted_cost_and_eviction()
                    test_retry_after()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_08_semver_sort",
            category="feature",
            prompt="Implement full SemVer 2.0.0 parsing & comparison in `semver.py` (including pre-release precedence and build metadata ignoring) so `test_semver.py` passes.",
            files={
                "semver.py": textwrap.dedent("""\
                    def parse_semver(v: str):
                        parts = v.split(".")
                        return tuple(int(p) for p in parts)

                    def sort_versions(versions: list[str]) -> list[str]:
                        return sorted(versions, key=parse_semver)
                """),
            },
            test_file="test_semver.py",
            test_code=textwrap.dedent("""\
                from semver import sort_versions, compare_semver

                def test_prerelease_and_build():
                    vs = [
                        "1.0.0",
                        "1.0.0-rc.1",
                        "1.0.0-beta.11",
                        "1.0.0-beta.2",
                        "1.0.0-beta",
                        "1.0.0-alpha.beta",
                        "1.0.0-alpha.1",
                        "1.0.0-alpha",
                        "2.0.0",
                        "1.10.0",
                        "1.2.0",
                    ]
                    assert sort_versions(vs) == [
                        "1.0.0-alpha",
                        "1.0.0-alpha.1",
                        "1.0.0-alpha.beta",
                        "1.0.0-beta",
                        "1.0.0-beta.2",
                        "1.0.0-beta.11",
                        "1.0.0-rc.1",
                        "1.0.0",
                        "1.2.0",
                        "1.10.0",
                        "2.0.0",
                    ]
                    assert compare_semver("1.0.0+build.1", "1.0.0+build.2") == 0
                    assert compare_semver("1.0.0-1", "1.0.0-alpha") < 0  # numeric < non-numeric

                if __name__ == "__main__":
                    test_prerelease_and_build()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_09_trie_wildcard",
            category="feature",
            prompt="Implement `Router` in `router.py` supporting static paths, `:param` segments, `*wildcard` tail capture, and priority (static > param > wildcard). Verify via `test_router.py`.",
            files={
                "router.py": textwrap.dedent("""\
                    class Router:
                        def __init__(self):
                            self.routes = []

                        def add(self, pattern: str, handler: str):
                            self.routes.append((pattern, handler))

                        def match(self, path: str):
                            raise NotImplementedError
                """),
            },
            test_file="test_router.py",
            test_code=textwrap.dedent("""\
                from router import Router

                def test_priority_and_params():
                    r = Router()
                    r.add("/files/*filepath", "files")
                    r.add("/users/:id/profile", "user_profile")
                    r.add("/users/me/profile", "my_profile")
                    r.add("/users/:id/:section", "user_section")
                    assert r.match("/users/me/profile") == ("my_profile", {})
                    assert r.match("/users/42/profile") == ("user_profile", {"id": "42"})
                    assert r.match("/users/42/settings") == ("user_section", {"id": "42", "section": "settings"})
                    assert r.match("/files/a/b/c.txt") == ("files", {"filepath": "a/b/c.txt"})
                    assert r.match("/unknown/path") is None

                if __name__ == "__main__":
                    test_priority_and_params()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_10_patch_applier",
            category="bugfix",
            prompt="Fix `diffapply.py` which applies simple unified diffs (multiple hunks with line offsets) to source text. Inspect `diffapply.py` and `test_diffapply.py`, fix the bugs, and verify.",
            files={
                "diffapply.py": textwrap.dedent("""\
                    import re

                    HUNK_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")

                    def apply_unified_diff(original: str, diff_text: str) -> str:
                        lines = original.splitlines(keepends=True)
                        # Buggy: applies hunks directly using unadjusted line numbers
                        diff_lines = diff_text.splitlines(keepends=True)
                        i = 0
                        while i < len(diff_lines):
                            m = HUNK_RE.match(diff_lines[i])
                            if not m:
                                i += 1
                                continue
                            old_start = int(m.group(1)) - 1
                            i += 1
                            new_chunk = []
                            old_len = 0
                            while i < len(diff_lines) and not diff_lines[i].startswith("@@"):
                                dl = diff_lines[i]
                                if dl.startswith(" "):
                                    new_chunk.append(dl[1:])
                                    old_len += 1
                                elif dl.startswith("-"):
                                    old_len += 1
                                elif dl.startswith("+"):
                                    new_chunk.append(dl[1:])
                                i += 1
                            lines[old_start : old_start + old_len] = new_chunk
                        return "".join(lines)
                """),
            },
            test_file="test_diffapply.py",
            test_code=textwrap.dedent("""\
                from diffapply import apply_unified_diff

                def test_multi_hunk_offset_and_validation():
                    orig = "l1\\nl2\\nl3\\nl4\\nl5\\nl6\\nl7\\nl8\\n"
                    diff = (
                        "--- a/f.txt\\n+++ b/f.txt\\n"
                        "@@ -1,3 +1,5 @@\\n l1\\n+a\\n+b\\n l2\\n l3\\n"
                        "@@ -6,3 +8,2 @@\\n l6\\n-l7\\n l8\\n"
                    )
                    res = apply_unified_diff(orig, diff)
                    assert res == "l1\\na\\nb\\nl2\\nl3\\nl4\\nl5\\nl6\\nl8\\n"

                def test_context_mismatch_raises():
                    orig = "a\\nb\\nc\\n"
                    bad_diff = "@@ -1,2 +1,2 @@\\n a\\n-WRONG\\n+x\\n"
                    try:
                        apply_unified_diff(orig, bad_diff)
                        assert False, "expected ValueError on context mismatch"
                    except ValueError:
                        pass

                if __name__ == "__main__":
                    test_multi_hunk_offset_and_validation()
                    test_context_mismatch_raises()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_11_sql_where",
            category="feature",
            prompt="Implement `filter_rows(rows, where_clause)` in `query.py` supporting `=`, `!=`, `<`, `<=`, `>`, `>=`, `AND`, `OR`, `NOT`, parentheses, numbers, and single-quoted strings. Verify with `test_query.py`.",
            files={
                "query.py": textwrap.dedent("""\
                    def filter_rows(rows: list[dict], where: str) -> list[dict]:
                        raise NotImplementedError
                """),
            },
            test_file="test_query.py",
            test_code=textwrap.dedent("""\
                from query import filter_rows

                def test_queries():
                    rows = [
                        {"id": 1, "dept": "eng", "salary": 150, "active": 1},
                        {"id": 2, "dept": "eng", "salary": 110, "active": 0},
                        {"id": 3, "dept": "ops", "salary": 130, "active": 1},
                        {"id": 4, "dept": "sales", "salary": 160, "active": 1},
                    ]
                    r1 = filter_rows(rows, "dept = 'eng' AND salary >= 120")
                    assert [r["id"] for r in r1] == [1]
                    r2 = filter_rows(rows, "(dept = 'eng' OR dept = 'ops') AND active = 1")
                    assert [r["id"] for r in r2] == [1, 3]
                    r3 = filter_rows(rows, "NOT dept = 'eng' AND salary > 130")
                    assert [r["id"] for r in r3] == [4]
                    r4 = filter_rows(rows, "dept = 'sales' OR dept = 'ops' AND salary > 140")
                    # AND binds tighter than OR!
                    assert [r["id"] for r in r4] == [4]

                if __name__ == "__main__":
                    test_queries()
                    print("ALL_PASS")
            """),
        ),
        AgentTask(
            task_id="agent_12_json_patch",
            category="bugfix",
            prompt="Fix RFC 6902 JSON Patch implementation in `jpatch.py` (`add`, `remove`, `replace`, `move`, `test`, JSON pointer escaping `~0`/`~1`, and atomic rollback on failure). Verify via `test_jpatch.py`.",
            files={
                "jpatch.py": textwrap.dedent("""\
                    def apply_patch(doc, ops: list[dict]):
                        for op in ops:
                            parts = op["path"].lstrip("/").split("/")
                            cur = doc
                            for p in parts[:-1]:
                                cur = cur[int(p)] if isinstance(cur, list) else cur[p]
                            key = parts[-1]
                            if op["op"] == "replace":
                                cur[key] = op["value"]
                        return doc
                """),
            },
            test_file="test_jpatch.py",
            test_code=textwrap.dedent("""\
                from jpatch import apply_patch

                def test_rfc6902_ops():
                    doc = {"a/b": {"c~d": [10, 20]}, "x": 1}
                    ops = [
                        {"op": "add", "path": "/a~1b/c~0d/1", "value": 15},
                        {"op": "add", "path": "/a~1b/c~0d/-", "value": 30},
                        {"op": "move", "from": "/x", "path": "/y"},
                        {"op": "test", "path": "/y", "value": 1},
                        {"op": "remove", "path": "/a~1b/c~0d/0"},
                    ]
                    out = apply_patch(doc, ops)
                    assert out == {"a/b": {"c~d": [15, 20, 30]}, "y": 1}
                    assert doc["x"] == 1, "must not mutate original on success either"

                def test_atomic_failure():
                    doc = {"a": 1}
                    try:
                        apply_patch(doc, [
                            {"op": "replace", "path": "/a", "value": 99},
                            {"op": "test", "path": "/a", "value": 5},
                        ])
                        assert False, "expected ValueError"
                    except ValueError:
                        assert doc == {"a": 1}

                if __name__ == "__main__":
                    test_rfc6902_ops()
                    test_atomic_failure()
                    print("ALL_PASS")
            """),
        ),
    ]


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the repository workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file in the repository with new content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository test suite and return exit code, stdout, and stderr.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call when all tests pass and the task is complete.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def parse_tool_calls_from_text(text: str) -> list[dict]:
    """Fallback parser if the model emits JSON tool calls in text instead of OpenAI tool_calls."""
    calls = []
    # Match fenced ```json ... ``` or bare JSON objects with "name" and "arguments"
    blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    candidates = blocks if blocks else [text]
    for blk in candidates:
        blk = blk.strip()
        # Try parsing whole block
        try:
            obj = json.loads(blk)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and "name" in item:
                        calls.append(item)
            elif isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
            if calls:
                return calls
        except Exception:
            pass
        # Try extracting JSON objects
        for m in re.finditer(r'\{[^{}]*"name"\s*:\s*"[^"]+"[\s\S]*?\}', blk):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and "name" in obj:
                    calls.append(obj)
            except Exception:
                continue
    return calls


def run_agent_task(
    task: AgentTask,
    chat_fn: Callable[[list[dict], list[dict]], dict],
) -> dict:
    """Execute one stateful multi-turn coding agent episode in an isolated temp workspace."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"{task.task_id}_") as tmp:
        root = Path(tmp)
        for rel, content in task.files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        (root / task.test_file).write_text(task.test_code, encoding="utf-8")

        sys_prompt = (
            "You are an autonomous software engineering agent working in a local repository. "
            "Use the provided tools (`list_files`, `read_file`, `write_file`, `run_tests`, `finish`) to inspect the code, "
            "fix bugs or implement required functionality, run tests to verify, and call `finish` once all tests pass. "
            "Do NOT modify the test file. If tool calling is unavailable, output a JSON object "
            '{"name": "<tool>", "arguments": {...}} inside a ```json block.'
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]
        turns = 0
        tool_calls_made = 0
        tool_errors = 0
        finished = False

        for turn in range(task.max_turns):
            turns += 1
            try:
                resp = chat_fn(messages, TOOLS_SCHEMA)
            except Exception as e:
                tool_errors += 1
                messages.append({"role": "user", "content": f"Model/server error: {str(e)[:200]}. Retry."})
                continue
            content = resp.get("content") or ""
            raw_calls = resp.get("tool_calls") or []
            parsed_calls = []
            malformed_raw = False
            for tc in raw_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                        tool_errors += 1
                        malformed_raw = True
                if not isinstance(args, dict):
                    args = {}
                    tool_errors += 1
                    malformed_raw = True
                parsed_calls.append({"id": tc.get("id", f"call_{turn}_{len(parsed_calls)}"), "name": fn.get("name", ""), "arguments": args})

            if malformed_raw:
                # Never replay unparseable raw tool_calls JSON into chat history (poisons llama-server's Jinja parser with HTTP 500s on all subsequent turns).
                messages.append({"role": "assistant", "content": content or "[malformed tool call]"})
                messages.append({
                    "role": "user",
                    "content": "ERROR: Your previous tool call had malformed or truncated JSON arguments and could not be executed. Please retry with valid JSON arguments.",
                })
                continue

            if not parsed_calls and content:
                fb = parse_tool_calls_from_text(content)
                for j, item in enumerate(fb):
                    parsed_calls.append({"id": f"fb_{turn}_{j}", "name": item.get("name", ""), "arguments": item.get("arguments", {})})

            # Append assistant turn
            asst_msg = {"role": "assistant", "content": content}
            if raw_calls:
                asst_msg["tool_calls"] = raw_calls
            messages.append(asst_msg)

            if not parsed_calls:
                # Prompt once to use a tool if stuck
                messages.append({"role": "user", "content": "Please invoke one of the available tools (`read_file`, `write_file`, `run_tests`, or `finish`)."})
                continue

            for call in parsed_calls:
                tool_calls_made += 1
                name = call["name"]
                args = call.get("arguments") or {}
                if not isinstance(args, dict):
                    args = {}
                    tool_errors += 1
                if name == "list_files":
                    flist = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in str(p))
                    result = json.dumps(flist)
                elif name == "read_file":
                    rel = str(args.get("path", "")).lstrip("/")
                    target = (root / rel).resolve()
                    if not str(target).startswith(str(root.resolve())) or not target.is_file():
                        result = f"ERROR: file not found: {rel}"
                        tool_errors += 1
                    else:
                        result = target.read_text(encoding="utf-8")
                elif name == "write_file":
                    rel = str(args.get("path", "")).strip().lstrip("/")
                    if not rel or rel in (".", ".."):
                        result = "ERROR: missing or invalid file path."
                        tool_errors += 1
                    elif rel == task.test_file:
                        result = "ERROR: modifying the test file is forbidden."
                        tool_errors += 1
                    else:
                        target = (root / rel).resolve()
                        if not str(target).startswith(str(root.resolve())) or target.is_dir():
                            result = "ERROR: invalid path (outside workspace or directory)."
                            tool_errors += 1
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(args.get("content", "")), encoding="utf-8")
                            result = f"OK: wrote {len(str(args.get('content', '')))} bytes to {rel}"
                elif name == "run_tests":
                    try:
                        proc = subprocess.run(
                            ["python3", task.test_file],
                            cwd=root,
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        result = f"exit_code={proc.returncode}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
                    except subprocess.TimeoutExpired:
                        result = "ERROR: test execution timed out (10s)"
                elif name == "finish":
                    finished = True
                    result = "DONE"
                else:
                    result = f"ERROR: unknown tool {name}"
                    tool_errors += 1

                if raw_calls:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": result})
                else:
                    messages.append({"role": "user", "content": f"Tool `{name}` output:\n{result}"})

            if finished:
                break

        # Authoritative final test verification (overwrite test file back to pristine just in case)
        (root / task.test_file).write_text(task.test_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["python3", task.test_file],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            passed = proc.returncode == 0 and "ALL_PASS" in proc.stdout
            err_tail = proc.stderr[-400:] if not passed else ""
        except Exception as e:
            passed = False
            err_tail = str(e)

    return {
        "task_id": task.task_id,
        "category": task.category,
        "passed": passed,
        "turns": turns,
        "tool_calls": tool_calls_made,
        "tool_errors": tool_errors,
        "finished_clean": finished,
        "elapsed_s": round(time.time() - t0, 2),
        "err_tail": err_tail,
    }
