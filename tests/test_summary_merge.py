from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

from mil.utils import merge_json_results


def _write_one(path: str, seed: int) -> None:
    merge_json_results(
        Path(path),
        [{"encoder": "dinov3", "model": "abmil", "objective": "none", "seed": seed}],
    )


def test_parallel_summary_writers_are_merged(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_write_one, args=(str(path), seed)) for seed in (42, 24, 12)]

    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
        assert worker.exitcode == 0

    rows = json.loads(path.read_text(encoding="utf-8"))
    assert {row["seed"] for row in rows} == {42, 24, 12}
