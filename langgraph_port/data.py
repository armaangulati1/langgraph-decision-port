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
def original_agent_runs() -> tuple[dict, ...]:
    """The redacted run records the parity comparison is computed from.

    One record per case, carrying the model name, run timestamps, split, token
    usage and the recorded decision. See `data/provenance/README.md` for exactly
    which fields were kept and which were dropped.
    """
    path = _DATA / "provenance" / "original_agent_runs.redacted.jsonl"
    return tuple(json.loads(line) for line in path.read_text().splitlines() if line.strip())


@lru_cache(maxsize=1)
def original_agent_decisions() -> dict[str, dict]:
    """Recorded decisions, keyed by case id, derived from the run records.

    This is a projection of `original_agent_runs()`, not a separate hand-kept
    file, so the parity numbers cannot drift away from the evidence behind them.
    """
    return {
        r["case_id"]: {"action": r["decision_action"], "split": r["split"]}
        for r in original_agent_runs()
    }
