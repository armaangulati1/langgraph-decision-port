"""The human-in-the-loop interrupt gate must pause and resume correctly."""

from __future__ import annotations

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from langgraph_port.graph import build_graph, run_case


def _run_to_gate(case_id="case-001"):
    graph = build_graph()
    config = {"configurable": {"thread_id": f"t-{case_id}"}}
    state = graph.invoke({"case_id": case_id}, config)
    return graph, config, state


def test_graph_pauses_at_human_approval():
    _, _, state = _run_to_gate()
    assert "__interrupt__" in state
    payload = state["__interrupt__"][0].value
    assert payload["proposed_decision"] == "submit"
    assert "proposed_action" in payload


def test_graph_does_not_finalize_before_approval():
    _, _, state = _run_to_gate()
    # final_status is only written by the human_approval node, post-resume.
    assert state.get("final_status") is None


def test_resume_with_approval_executes():
    graph, config, _ = _run_to_gate()
    final = graph.invoke(
        Command(resume={"approved": True, "reviewer": "dr-a"}), config
    )
    assert final["approved"] is True
    assert final["reviewer"] == "dr-a"
    assert final["final_status"] == "executed"


def test_resume_with_rejection_holds():
    graph, config, _ = _run_to_gate()
    final = graph.invoke(
        Command(resume={"approved": False, "reviewer": "dr-b"}), config
    )
    assert final["approved"] is False
    assert final["final_status"] == "held_for_review"


def test_run_case_helper_roundtrip():
    final = run_case("case-012", approved=True)
    assert final["action"] == "deny-risk"
    assert final["final_status"] == "executed"


def test_malformed_resume_is_rejected_at_the_gate():
    """The gate is the untrusted boundary, so a bad payload must fail loudly."""
    graph, config, _ = _run_to_gate("case-003")
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume=True), config)


def test_a_rejected_resume_leaves_the_thread_unfinalized():
    """A failed resume must not half-execute the proposed action."""
    graph, config, _ = _run_to_gate("case-003")
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={"approved": "maybe"}), config)
    assert graph.get_state(config).values.get("final_status") is None


def test_interrupt_payload_is_read_off_the_validated_decision():
    _, _, state = _run_to_gate("case-012")
    payload = state["__interrupt__"][0].value
    decision = state["decision"]
    assert payload["proposed_decision"] == decision.action.value == "deny-risk"
    assert payload["rationale"] == decision.rationale
