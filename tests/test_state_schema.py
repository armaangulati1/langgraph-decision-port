"""Decision schema validation and state typing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from langgraph_port.state import Decision, DecisionAction, ReviewDecision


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


# --- ReviewDecision: the only untrusted input in the system ------------------


def test_review_decision_accepts_a_well_formed_verdict():
    verdict = ReviewDecision.from_resume({"approved": True, "reviewer": "dr-a"})
    assert verdict.approved is True
    assert verdict.reviewer == "dr-a"


def test_review_decision_defaults_the_reviewer_when_absent():
    assert ReviewDecision.from_resume({"approved": False}).reviewer == "unknown"


@pytest.mark.parametrize("payload", [True, False, None, "approved", 1, ["approved"]])
def test_review_decision_rejects_a_non_mapping_resume(payload):
    """Command(resume=True) is the obvious wrong call. It must not crash the node."""
    with pytest.raises(ValidationError):
        ReviewDecision.from_resume(payload)


def test_review_decision_requires_the_approved_field():
    with pytest.raises(ValidationError):
        ReviewDecision.from_resume({"reviewer": "dr-a"})


def test_review_decision_rejects_an_empty_reviewer():
    with pytest.raises(ValidationError):
        ReviewDecision.from_resume({"approved": True, "reviewer": ""})


def test_review_decision_rejects_a_non_boolean_approval():
    with pytest.raises(ValidationError):
        ReviewDecision.from_resume({"approved": "maybe", "reviewer": "dr-a"})
