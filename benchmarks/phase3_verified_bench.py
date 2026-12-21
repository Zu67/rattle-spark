#!/usr/bin/env python3
"""Phase 3 verified-executable benchmark harness.

Default mode requires a live ``rattle verdict -O3`` static-PIE and refuses
to time unproved ``.so`` artifacts. Use ``--skip-rattle-on-vm`` /
``--verify-mode`` only to unit-test the harness contract on VMs without
Rattle; that path never emits verified-execution claims.

    PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py
    PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py --skip-rattle-on-vm --out /tmp/p3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_spark.phase3 import (  # noqa: E402
    PHASE3_QUERIES,
    QUERY_BY_NAME,
    MUL_ADD,
    analyze_query,
    interpret_args,
    write_report,
)
from rattle_spark.verified_exec import UnprovedArtifactError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-rattle-on-vm",
        action="store_true",
        help="Do not invoke rattle; never emit verified-executable timings.",
    )
    parser.add_argument(
        "--verify-mode",
        action="store_true",
        help="Alias of --skip-rattle-on-vm for harness unit tests.",
    )
    parser.add_argument("--out", type=Path, default=HERE, help="JSON/MD output directory")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="Query name (repeatable). Default: add, mul-add, CASE, five-col.",
    )
    parser.add_argument("--no-prove", action="store_true", help="Skip even the skip-rattle stub")
    args = parser.parse_args(argv)

    mode = interpret_args(args.skip_rattle_on_vm, args.verify_mode)
    names = args.query or [q.name for q in PHASE3_QUERIES]
    queries = []
    for name in names:
        if name == MUL_ADD.name:
            queries.append(MUL_ADD)
        elif name in QUERY_BY_NAME:
            queries.append(QUERY_BY_NAME[name])
        else:
            parser.error(f"unknown query {name}")

    work = args.out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    reports = []
    for query in queries:
        print(f"== {query.name}: {query.sql.strip()} ==", flush=True)
        report = analyze_query(
            query,
            work / query.name,
            mode=mode,
            nrows=args.rows,
            repeats=args.repeats,
            warmups=args.warmups,
            prove=not args.no_prove,
        )
        reports.append(report)
        c_ms = (report.get("c_o3_native") or {}).get("fileio_median_s")
        print(f"   C file-I/O median: {None if c_ms is None else c_ms * 1000:.3f} ms", flush=True)
        verified = report.get("verified_pie") or {}
        for tag, entry in verified.items():
            print(f"   PIE {tag}: {entry.get('status')} {entry.get('label')}", flush=True)

    json_path, md_path = write_report(reports, args.out)
    print(md_path.read_text())
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    if mode.require_verified_pie:
        missing = [
            r["query"]
            for r in reports
            if not any((r.get("verified_pie") or {}).get(tag, {}).get("proved") for tag in ("A", "E"))
        ]
        if missing:
            raise UnprovedArtifactError(
                "default mode produced no verified PIE timings for: " + ", ".join(missing)
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except UnprovedArtifactError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
