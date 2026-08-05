"""The recorded-run file behind every original-agent number in the README.

A comparison against another system is only as good as the record it is computed
from, so the record is checked here rather than trusted: one entry per case, a
single model, no errored runs, and actions inside the three-outcome vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from langgraph_port.data import case_ids, original_agent_decisions, original_agent_runs

ROOT = Path(__file__).resolve().parent.parent
PROVENANCE = ROOT / "data" / "provenance" / "original_agent_runs.redacted.jsonl"

VALID_ACTIONS = {"submit", "request-more-info", "deny-risk"}
REQUIRED_FIELDS = {
    "case_id",
    "split",
    "source_file",
    "run_started_at",
    "run_completed_at",
    "model",
    "planner_latency_ms",
    "input_tokens",
    "output_tokens",
    "estimated_cost_usd",
    "tool_calls",
    "error",
    "decision_action",
    "decision_confidence",
    "decision_rationale",
}


def test_provenance_file_is_committed():
    assert PROVENANCE.exists(), "the parity numbers have no evidence behind them"


def test_one_record_per_case_and_no_extras():
    recorded = {r["case_id"] for r in original_agent_runs()}
    assert recorded == set(case_ids())
    assert len(original_agent_runs()) == len(case_ids()) == 48


@pytest.mark.parametrize("field", sorted(REQUIRED_FIELDS))
def test_every_record_carries_every_documented_field(field):
    for record in original_agent_runs():
        assert field in record, f"{record.get('case_id')} is missing {field}"


def test_every_record_names_the_same_model():
    models = {r["model"] for r in original_agent_runs()}
    assert models == {"claude-sonnet-4-5"}, models


def test_every_record_is_from_the_same_run_date():
    dates = {r["run_started_at"][:10] for r in original_agent_runs()}
    assert dates == {"2026-06-23"}, dates


def test_no_record_errored():
    failed = [r["case_id"] for r in original_agent_runs() if r["error"] is not None]
    assert not failed, failed


def test_splits_are_disjoint_and_cover_every_case():
    by_split: dict[str, set[str]] = {}
    for record in original_agent_runs():
        by_split.setdefault(record["split"], set()).add(record["case_id"])
    assert set(by_split) == {"locked_test", "dev"}
    assert not by_split["locked_test"] & by_split["dev"]
    assert len(by_split["locked_test"]) == 16
    assert len(by_split["dev"]) == 32


def test_every_recorded_action_is_a_valid_outcome():
    for record in original_agent_runs():
        assert record["decision_action"] in VALID_ACTIONS, record["case_id"]


def test_every_record_carries_a_substantive_rationale():
    """Bare actions would not let a reader audit the four disagreements."""
    for record in original_agent_runs():
        assert len(record["decision_rationale"]) > 100, record["case_id"]


def test_decisions_are_derived_from_the_record_not_hand_maintained():
    """A separately edited summary file is how numbers drift from evidence."""
    derived = original_agent_decisions()
    for record in original_agent_runs():
        assert derived[record["case_id"]]["action"] == record["decision_action"]
        assert derived[record["case_id"]]["split"] == record["split"]
    assert not (ROOT / "data" / "original_agent_decisions.json").exists()


def test_file_is_one_json_object_per_line():
    lines = [ln for ln in PROVENANCE.read_text().splitlines() if ln.strip()]
    assert len(lines) == 48
    for line in lines:
        assert isinstance(json.loads(line), dict)


def test_provenance_readme_documents_every_kept_field():
    text = (ROOT / "data" / "provenance" / "README.md").read_text()
    for field in sorted(REQUIRED_FIELDS):
        assert f"`{field}`" in text, f"{field} is committed but undocumented"
