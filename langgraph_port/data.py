"""Load the bundled synthetic cases, labels, and recorded parity decisions."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def case_ids() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in (_DATA / "cases").glob("case-*.json")))


def load_case(case_id: str) -> dict:
    path = _DATA / "cases" / f"{case_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown case: {case_id}")
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def labels() -> dict[str, dict]:
    return json.loads((_DATA / "labels.json").read_text())["labels"]


@lru_cache(maxsize=1)
def original_agent_decisions() -> dict[str, dict]:
    """First-party recorded decisions from the original agent's committed runs.

    Extracted from the original repo's data/runs/eval/{locked_test,dev}
    agent_runs.jsonl. Used for the zero-cost live-parity comparison.
    """
    return json.loads((_DATA / "original_agent_decisions.json").read_text())
