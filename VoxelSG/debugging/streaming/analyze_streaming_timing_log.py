#!/usr/bin/env python3
"""
Parse VoxelSG streaming_timing_log.txt (TSV) and print summary statistics.

Format (from VoxelStreamingManager.cpp):
  Frame\\tThread\\tFunction[::SubStep]\\tTime_ms

Usage:
  python analyze_streaming_timing_log.py [path/to/streaming_timing_log.txt]
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
        }
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n if n > 1 else 0.0
    return {
        "n": float(n),
        "mean": mean,
        "std": math.sqrt(var),
        "min": s[0],
        "max": s[-1],
        "p50": percentile(s, 50),
        "p95": percentile(s, 95),
        "p99": percentile(s, 99),
    }


def parse_lines(lines: Iterable[str]) -> list[tuple[int, str, str, float]]:
    rows: list[tuple[int, str, str, float]] = []
    for lineno, line in enumerate(lines, 1):
        if lineno == 1:
            line = line.lstrip("\ufeff")
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        if parts[0].strip().lower() == "frame":
            continue
        try:
            frame = int(parts[0].strip())
            thread = parts[1].strip()
            name = parts[2].strip()
            t = float(parts[3].strip())
        except ValueError:
            print(f"skip line {lineno}: {line[:80]!r}", file=sys.stderr)
            continue
        rows.append((frame, thread, name, t))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze streaming_timing_log.txt")
    ap.add_argument(
        "log_path",
        nargs="?",
        default=None,
        help="Path to streaming_timing_log.txt",
    )
    args = ap.parse_args()

    if args.log_path:
        path = Path(args.log_path)
    else:
        here = Path(__file__).resolve().parent
        candidates = [
            here / "streaming_timing_log.txt",
            Path.cwd() / "streaming_timing_log.txt",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            print(
                "streaming_timing_log.txt not found. Pass path as argument:\n"
                "  python analyze_streaming_timing_log.py D:\\\\path\\\\to\\\\streaming_timing_log.txt",
                file=sys.stderr,
            )
            return 1

    text = path.read_text(encoding="utf-8", errors="replace")
    rows = parse_lines(text.splitlines())

    if not rows:
        print(f"No data rows in {path}", file=sys.stderr)
        return 1

    frames = sorted({r[0] for r in rows})
    print(f"File: {path}")
    print(f"Rows: {len(rows)}  |  Frames: {len(frames)}  (min={frames[0]}, max={frames[-1]})")
    print()

    # --- By thread (all steps) ---
    by_thread: dict[str, list[float]] = defaultdict(list)
    for _, th, _, t in rows:
        by_thread[th].append(t)

    print("=== Time_ms by Thread (all sub-steps, not additive) ===")
    for th in sorted(by_thread.keys()):
        st = stats(by_thread[th])
        print(
            f"  {th:20s}  n={int(st['n']):6d}  "
            f"mean={st['mean']:8.4f}  p50={st['p50']:8.4f}  p95={st['p95']:8.4f}  p99={st['p99']:8.4f}  max={st['max']:10.4f}"
        )
    print()

    # --- Full label (Thread + name) ---
    full_key = lambda r: (r[1], r[2])
    by_label: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _, th, name, t in rows:
        by_label[(th, name)].append(t)

    print("=== Per step: mean / p95 / p99 (ms) - sorted by mean desc ===")
    table: list[tuple[float, str, str, dict[str, float]]] = []
    for (th, name), vals in by_label.items():
        st = stats(vals)
        table.append((st["mean"], th, name, st))
    table.sort(key=lambda x: -x[0])

    for mean, th, name, st in table[:60]:
        label = f"{th} :: {name}"
        if len(label) > 70:
            label = label[:67] + "..."
        print(
            f"  {label:72s}  n={int(st['n']):5d}  "
            f"mean={st['mean']:8.4f}  p95={st['p95']:8.4f}  p99={st['p99']:8.4f}"
        )
    if len(table) > 60:
        print(f"  ... ({len(table) - 60} more rows)")
    print()

    # --- TOTAL lines per frame per thread ---
    totals: dict[tuple[int, str], float] = defaultdict(float)
    for fr, th, name, t in rows:
        if name.endswith("TOTAL") or name == "TOTAL" or "::TOTAL" in name or name.endswith("::TOTAL"):
            totals[(fr, th)] += t

    if totals:
        print("=== Frame-level TOTAL (sum of rows ending with TOTAL per thread) ===")
        per_thread_tot: dict[str, list[float]] = defaultdict(list)
        for (fr, th), s in totals.items():
            per_thread_tot[th].append(s)
        for th in sorted(per_thread_tot.keys()):
            st = stats(per_thread_tot[th])
            print(
                f"  {th:20s}  frames_with_TOTAL={int(st['n']):5d}  "
                f"mean={st['mean']:8.4f} ms  p95={st['p95']:8.4f}  p99={st['p99']:8.4f}"
            )
        print()

    # --- Sub-step only (after ::) across threads ---
    by_sub: dict[str, list[float]] = defaultdict(list)
    for _, _, name, t in rows:
        if "::" in name:
            sub = name.split("::", 1)[1]
            by_sub[sub].append(t)

    if by_sub:
        print("=== By sub-step name only (merged across functions) ===")
        subs = sorted(by_sub.keys(), key=lambda k: -stats(by_sub[k])["mean"])
        for sub in subs[:40]:
            st = stats(by_sub[sub])
            print(
                f"  {sub:40s}  n={int(st['n']):5d}  "
                f"mean={st['mean']:8.4f}  p95={st['p95']:8.4f}"
            )
        print()

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
