"""Typed graph state and Pydantic decision schema for the prior-auth port.

LangGraph channels are declared with a TypedDict (`CaseState`). The final
structured decision is validated with a Pydantic model (`Decision`) so the port
carries the same schema discipline as the original agent.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, Field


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
    # Decision outputs.
    action: str
    confidence: float
    rationale: str
    proposed_action: dict[str, Any]
    requires_approval: bool
    # Human-in-the-loop gate outputs.
    approved: bool | None
    reviewer: str | None
    final_status: str | None
