"""report/missing_benchmark/run_benchmark.py: one failed replicate (audit 2026-12 #17)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "report" / "missing_benchmark"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_benchmark as rb  # noqa: E402


def test_a_failed_replicate_is_skipped_and_runs_csv_is_replaced_atomically(tmp_path, monkeypatch):
    (tmp_path / "runs.csv").write_text("previous\n")
    real = rb.run_task

    def flaky(task):
        if task.rep == 1:
            raise RuntimeError("boom")
        return real(task)

    monkeypatch.setattr(rb, "run_task", flaky)
    model, pattern = next(iter(rb.MODELS)), next(iter(rb.PATTERNS))
    assert rb.main(["--models", model, "--patterns", pattern, "--rates", "0.2", "--reps", "2",
                    "--n-obs", "200", "--draws", "5", "--jobs", "1", "--out", str(tmp_path)]) == 0
    rows = list(csv.DictReader((tmp_path / "runs.csv").open()))
    assert rows and {r["rep"] for r in rows} == {"0"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run_info.json", "runs.csv", "summary.csv"]
