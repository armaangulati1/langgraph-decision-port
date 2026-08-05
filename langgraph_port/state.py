"""Typed graph state and Pydantic decision schema for the prior-auth port.

LangGraph channels are declared with a TypedDict (`CaseState`). Two Pydantic
models carry the schema discipline:

* `Decision` is what the graph produces. It is written into the `decision`
  channel, so every node after `decide` reads a validated object rather than a
  loose bag of strings.
* `ReviewDecision` is what a human sends back through `Command(resume=...)`. It
  exists because the approval gate is the system's only untrusted input.

Requires Python 3.11 or newer (`enum.StrEnum`).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, Field, ValidationError


class DecisionAction(StrEnum):
    """Triage outcome for a prior-auth case (mirrors the original agent)."""

    SUBMIT = "submit"
    REQUEST_MORE_INFO = "request-more-info"
    DENY_RISK = "deny-risk"


class Decision(BaseModel):
    """Validated structured decision emitted by the graph."""

    action: DecisionAction
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=10)
    missing_fields: list[str] = Field(default_factory=list)
    failing_fields: list[str] = Field(default_factory=list)
    proposed_action: dict[str, Any] = Field(
        default_factory=dict,
        description="Downstream clinic-ops action to run only after human approval.",
    )


class ReviewDecision(BaseModel):
    """A human reviewer's verdict, arriving through `Command(resume=...)`.

    The approval gate is the only place where data from outside the system
    enters graph state, so it is validated rather than duck-typed. A bare
    `Command(resume=True)` fails here with a readable error instead of an
    AttributeError inside the node.
    """

    approved: bool
    reviewer: str = Field(default="unknown", min_length=1)

    @classmethod
    def from_resume(cls, payload: Any) -> ReviewDecision:
        if not isinstance(payload, dict):
            raise ValidationError.from_exception_data(
                "ReviewDecision",
                [
                    {
                        "type": "dict_type",
                        "loc": ("resume",),
                        "input": payload,
                    }
                ],
            )
        return cls.model_validate(payload)


class CaseState(TypedDict, total=False):
    """Mutable state threaded through the LangGraph nodes."""

    # Inputs (set by load_case).
    case_id: str
    clinical_note: str
    condition: str
    drug: str
    # Policy-check outputs.
    extracted: dict[str, float | bool | None]
    missing_fields: list[str]
    failing_fields: list[str]
    # Decision outputs. `decision` is the validated object every downstream node
    # reads; the flat fields alongside it are the convenience projection used by
    # the scripts and the interrupt payload.
    decision: Decision
    action: str
    confidence: float
    rationale: str
    proposed_action: dict[str, Any]
    requires_approval: bool
    # Human-in-the-loop gate outputs.
    approved: bool | None
    reviewer: str | None
    final_status: str | None
