"""Decision schema validation and state typing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from langgraph_port.state import Decision, DecisionAction


def test_decision_accepts_valid_payload():
    d = Decision(
        action=DecisionAction.SUBMIT,
        confidence=1.0,
        rationale="All required fields present.",
    )
    assert d.action is DecisionAction.SUBMIT
    assert d.missing_fields == []


def test_decision_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        Decision(action=DecisionAction.SUBMIT, confidence=1.5, rationale="too long enough")


def test_decision_rejects_short_rationale():
    with pytest.raises(ValidationError):
        Decision(action=DecisionAction.DENY_RISK, confidence=0.5, rationale="no")


def test_decision_action_enum_values():
    assert {a.value for a in DecisionAction} == {
        "submit",
        "request-more-info",
        "deny-risk",
    }
