#!/usr/bin/env python3
"""Run pytest repeatedly and summarize failing test statistics.

Examples:
    Run CFL tests 20 times:
        poetry run python scripts/pytest_flaky_stats.py --runs 20 tests/test_cfl

    Run PRB tests 20 times:
        poetry run python scripts/pytest_flaky_stats.py --runs 20 tests/test_prb

    Run both CFL and PRB tests together 20 times:
        poetry run python scripts/pytest_flaky_stats.py --runs 20 \
            tests/test_cfl tests/test_prb

    Include JSON output (optional):
        poetry run python scripts/pytest_flaky_stats.py --runs 20 \
            tests/test_cfl tests/test_prb \
            --output-json tests/reports/flaky_stats.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
FAILED_OR_ERROR_RE = re.compile(
    r"^(?:FAILED|ERROR)\s+(.+?)(?:\s+-|$)",
    flags=re.MULTILINE,
)
ERROR_COLLECTING_RE = re.compile(
    r"^ERROR\s+collecting\s+(.+)$",
    flags=re.MULTILINE,
)


@dataclass
class TestFailureStat:
    """Failure counts for a single test node."""

    test: str
    failed_runs: int
    failure_rate_percent: float


@dataclass
class RunSummary:
    """Aggregate summary across all runs."""

    runs: int
    runs_with_failures: int
    failure_run_rate_percent: float
    pytest_args: list[str]
    test_stats: list[TestFailureStat]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run pytest multiple times and report failing test frequencies."
        )
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help=(
            "Pytest targets (files, folders, or node ids). Defaults to tests/."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of repeated pytest runs (default: 10).",
    )
    parser.add_argument(
        "--pytest-args",
        nargs=argparse.REMAINDER,
        default=[],
        help=(
            "Extra args passed to pytest. "
            "Use as last option, e.g. --pytest-args -k flaky -x"
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON summary.",
    )
    parser.add_argument(
        "--list-failures-only",
        action="store_true",
        help=(
            "Print only unique failing test node ids "
            "(one per line), without the summary table."
        ),
    )
    return parser.parse_args()


def run_pytest(cmd: list[str]) -> tuple[int, str]:
    """Run pytest and return exit code and combined output."""
    completed = subprocess.run(cmd, capture_output=True, text=True)
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    return completed.returncode, output


def extract_failed_tests(output: str) -> list[str]:
    """Extract failed/error test identifiers from pytest output."""
    clean_output = ANSI_ESCAPE_RE.sub("", output)
    failed_tests = set(FAILED_OR_ERROR_RE.findall(clean_output))
    failed_tests.update(
        f"collect::{path}" for path in ERROR_COLLECTING_RE.findall(clean_output)
    )
    return sorted(failed_tests)


def build_summary(
    runs: int,
    pytest_args: list[str],
    failure_counter: Counter[str],
    runs_with_failures: int,
) -> RunSummary:
    """Build structured summary data."""
    stats = [
        TestFailureStat(
            test=test,
            failed_runs=count,
            failure_rate_percent=100.0 * count / runs,
        )
        for test, count in failure_counter.most_common()
    ]
    return RunSummary(
        runs=runs,
        runs_with_failures=runs_with_failures,
        failure_run_rate_percent=100.0 * runs_with_failures / runs,
        pytest_args=pytest_args,
        test_stats=stats,
    )


def print_summary(summary: RunSummary) -> None:
    """Print a human-readable summary."""
    print("\n=== Failure statistics ===")
    print(
        "runs with failures: "
        f"{summary.runs_with_failures}/{summary.runs} "
        f"({summary.failure_run_rate_percent:.1f}%)"
    )

    if not summary.test_stats:
        print("no failing tests")
        return

    print("\nfailed tests by frequency:")
    for item in summary.test_stats:
        print(
            f"- {item.test}: "
            f"{item.failed_runs}/{summary.runs} "
            f"({item.failure_rate_percent:.1f}%)"
        )


def print_failures_only(summary: RunSummary) -> None:
    """Print only unique failing test names, one per line."""
    for item in summary.test_stats:
        print(item.test)


def write_json(summary: RunSummary, output_path: Path) -> None:
    """Write JSON summary to file."""
    payload = {
        "runs": summary.runs,
        "runs_with_failures": summary.runs_with_failures,
        "failure_run_rate_percent": summary.failure_run_rate_percent,
        "pytest_args": summary.pytest_args,
        "test_stats": [asdict(item) for item in summary.test_stats],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    """Program entrypoint."""
    args = parse_args()

    if args.runs < 1:
        print("--runs must be >= 1", file=sys.stderr)
        return 2

    targets = args.targets or ["tests"]
    cmd = [sys.executable, "-m", "pytest", "-q", *targets, *args.pytest_args]

    print("Running pytest repeatedly:")
    print(" ".join(cmd))

    failure_counter: Counter[str] = Counter()
    runs_with_failures = 0

    for index in range(1, args.runs + 1):
        exit_code, output = run_pytest(cmd)
        failed_tests = extract_failed_tests(output)
        run_status = "PASS" if exit_code == 0 else "FAIL"
        print(f"run {index:02d}: {run_status}")

        if exit_code != 0:
            runs_with_failures += 1

        if failed_tests:
            for test_name in failed_tests:
                failure_counter[test_name] += 1

    summary = build_summary(
        runs=args.runs,
        pytest_args=cmd[2:],
        failure_counter=failure_counter,
        runs_with_failures=runs_with_failures,
    )

    if args.list_failures_only:
        print_failures_only(summary)
    else:
        print_summary(summary)

    if args.output_json is not None:
        write_json(summary, args.output_json)
        print(f"\nJSON written to: {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
