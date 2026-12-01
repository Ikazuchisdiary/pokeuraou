"""Unified local check runner mirroring CI lint and audit checks.

Default mode runs fast checks (a few seconds):
    - ruff check .
    - tools/agent_drift.py --check
    - tools/engine_gate_audit.py --check
    - tools/engine_coverage.py --check
    - tests/test_line_endings.py
    - tests/test_no_machine_specific_paths.py
    - tools/check_terms.py --diff

Use `--full` to also run `cargo test --release`, `pytest`, and `tools/ci_skip_audit.py`,
plus `tools/ci_torch_tests.py --check` when torch is absent (as CI's `suite` job does).

Usage:
    uv run python tools/check.py
    uv run python tools/check.py --full
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUNIT_PATH = ROOT / "reports" / "pytest.xml"

#: Default skip budgets when an optional local dependency is absent (mirrors `.github/workflows/ci.yml`).
DEFAULT_ABSENT_BUDGETS = {
    "standings": 9,
    "vendor": 2,
    "torch": 30,
    "cuda": 36,
}


@dataclass(frozen=True)
class Step:
    name: str
    cmd: list[str]
    cwd: Path = ROOT


def _torch_absent() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return True
    return False


def _detect_local_absent(overrides: list[str]) -> list[str]:
    """Detect absent optional dependencies on this machine for `ci_skip_audit.py`."""
    absent: dict[str, int] = {}

    standings = ROOT / "data" / "standings"
    if not (standings.exists() and any(standings.glob("*.json*"))):
        absent["standings"] = DEFAULT_ABSENT_BUDGETS["standings"]

    if not (ROOT / "vendor" / "pokemon-showdown" / ".git").exists():
        absent["vendor"] = DEFAULT_ABSENT_BUDGETS["vendor"]

    try:
        import torch

        if not torch.cuda.is_available():
            absent["cuda"] = DEFAULT_ABSENT_BUDGETS["cuda"]
    except Exception:
        absent["torch"] = DEFAULT_ABSENT_BUDGETS["torch"]

    for item in overrides:
        name, sep, count_s = item.partition("=")
        if sep and count_s.isdigit():
            count = int(count_s)
            if count == 0:
                absent.pop(name, None)
            else:
                absent[name] = count

    args: list[str] = []
    for name, count in sorted(absent.items()):
        args.extend(["--absent", f"{name}={count}"])
    return args


def _build_steps(args: argparse.Namespace) -> list[Step]:
    py = sys.executable
    steps: list[Step] = [
        Step("ruff", [py, "-m", "ruff", "check", "."]),
        Step("agent-drift", [py, "tools/agent_drift.py", "--check"]),
        Step("engine-gate-audit", [py, "tools/engine_gate_audit.py", "--check"]),
        Step("engine-coverage", [py, "tools/engine_coverage.py", "--check"]),
        Step("line-endings", [py, "-m", "pytest", "tests/test_line_endings.py", "-n", "0"]),
        Step(
            "no-machine-paths",
            [py, "-m", "pytest", "tests/test_no_machine_specific_paths.py", "-n", "0"],
        ),
    ]
    if not args.skip_terms:
        steps.append(Step("terms", [py, "tools/check_terms.py", "--diff"]))

    if args.full:
        steps.extend(
            [
                Step(
                    "cargo-test",
                    ["cargo", "test", "--release", "--manifest-path", "rust/Cargo.toml"],
                ),
                Step("pytest", [py, "-m", "pytest", f"--junitxml={JUNIT_PATH.relative_to(ROOT).as_posix()}"]),
                Step(
                    "ci-skip-audit",
                    [
                        py,
                        "tools/ci_skip_audit.py",
                        "--junit",
                        JUNIT_PATH.relative_to(ROOT).as_posix(),
                        *_detect_local_absent(args.absent),
                    ],
                ),
            ]
        )
        if _torch_absent():
            # Every torch skip must sit in a file the `learn` job runs (IKA-465).
            steps.append(
                Step(
                    "ci-torch-tests",
                    [
                        py,
                        "tools/ci_torch_tests.py",
                        "--check",
                        JUNIT_PATH.relative_to(ROOT).as_posix(),
                    ],
                )
            )
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run repository lint, audit, and optional test checks.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also run cargo test --release, full pytest suite, and ci_skip_audit.",
    )
    parser.add_argument(
        "--skip-terms",
        action="store_true",
        help="Skip .yomiyasu-words terminology check on prose diff.",
    )
    parser.add_argument(
        "--absent",
        action="append",
        default=[],
        metavar="NAME=N",
        help="Override auto-detected `--absent` budget for ci_skip_audit (use NAME=0 to clear).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first failed step.",
    )
    args = parser.parse_args(argv)

    steps = _build_steps(args)
    results: list[tuple[str, bool, float]] = []

    for step in steps:
        if step.name == "pytest" and JUNIT_PATH.exists():
            JUNIT_PATH.unlink()
        if step.name == "ci-skip-audit" and not JUNIT_PATH.exists():
            print("==> ci-skip-audit", flush=True)
            print("    SKIP (reports/pytest.xml not produced by pytest)", flush=True)
            results.append((step.name, False, 0.0))
            if args.fail_fast:
                break
            continue
        if step.name == "ci-torch-tests" and not JUNIT_PATH.exists():
            # Only meaningful against a report; ci-skip-audit already failed on its absence.
            print("==> ci-torch-tests", flush=True)
            print("    SKIP (reports/pytest.xml not produced by pytest)", flush=True)
            continue

        print(f"==> {step.name}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(step.cmd, cwd=step.cwd)
        elapsed = time.perf_counter() - t0
        ok = proc.returncode == 0
        results.append((step.name, ok, elapsed))
        status = "PASS" if ok else f"FAIL (exit {proc.returncode})"
        print(f"    {status} ({elapsed:.1f}s)", flush=True)
        if not ok and args.fail_fast:
            break

    print("\nSummary:")
    failed = 0
    for name, ok, elapsed in results:
        mark = "OK  " if ok else "FAIL"
        print(f"  [{mark}] {name:<18} {elapsed:.1f}s")
        if not ok:
            failed += 1

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
