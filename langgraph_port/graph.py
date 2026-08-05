"""The prior-auth decision flow as a LangGraph StateGraph.

Topology (see README for the ASCII diagram):

    START -> load_case -> policy_check -> decide
    decide --(conditional on action)--> prepare_submission
                                      |-> prepare_info_request
                                      |-> prepare_denial
    prepare_* -> human_approval (interrupt) -> END

`decide` is deterministic (see policy.py) so the whole graph runs with no API
calls. `human_approval` pauses the graph with LangGraph's `interrupt()`; a human
resumes it with `Command(resume={"approved": ..., "reviewer": ...})`.

Checkpointing: `build_graph()` takes any `BaseCheckpointSaver`. `MemorySaver` is
the default because it needs no files, but it is in-process only, so a paused
thread dies with the process. `sqlite_checkpointer()` below is the durable
option: the paused thread survives process restart and can be resumed by a
different process from the same database file.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langgraph_port.data import load_case as _load_case_data
from langgraph_port.policy import evaluate, extract_fields, policy_for
from langgraph_port.state import CaseState, Decision, DecisionAction, ReviewDecision

# Confidence assigned to a fully deterministic outcome. It is a fixed constant,
# not a model probability, and is documented as such in the README.
_DETERMINISTIC_CONFIDENCE = 1.0

# Putting a Pydantic model in graph state means the checkpointer has to
# deserialize a project-defined type. LangGraph's default serializer allows that
# but warns, and refuses it outright under LANGGRAPH_STRICT_MSGPACK=true. Naming
# the two types explicitly keeps the port working under the strict setting
# instead of relying on the permissive default.
PORT_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[Decision, DecisionAction])


# --- Nodes ------------------------------------------------------------------


def load_case(state: CaseState) -> dict[str, Any]:
    """Load the synthetic case (note + payer policy) by id."""
    case = _load_case_data(state["case_id"])
    return {
        "clinical_note": case["clinical_note"],
        "condition": case["condition"],
        "drug": case.get("drug", ""),
    }


def policy_check(state: CaseState) -> dict[str, Any]:
    """Deterministically extract required fields and evaluate the policy."""
    specs = policy_for(state["condition"])
    extracted = extract_fields(state["clinical_note"], specs)
    outcome = evaluate(extracted, specs)
    return {
        "extracted": extracted,
        "missing_fields": list(outcome.missing_fields),
        "failing_fields": list(outcome.failing_fields),
        # Stash the rule outcome for `decide` to package.
        "action": outcome.action,
        "rationale": outcome.rationale,
    }


def decide(state: CaseState) -> dict[str, Any]:
    """Package the rule outcome into a validated Decision and set the routing.

    The `Decision` model is written into graph state, not just constructed and
    discarded: everything downstream (the router, the `prepare_*` nodes, the
    approval gate) reads the validated object, so an invalid decision cannot
    reach the human gate. It also has to survive checkpoint serialization, which
    `tests/test_checkpointing.py` asserts against the SQLite saver.
    """
    decision = Decision(
        action=DecisionAction(state["action"]),
        confidence=_DETERMINISTIC_CONFIDENCE,
        rationale=state["rationale"],
        missing_fields=state.get("missing_fields", []),
        failing_fields=state.get("failing_fields", []),
    )
    # Every terminal outcome touches the outside world (submit a PA, draft a
    # provider email, or record a denial), so every path requires human sign-off.
    return {
        "decision": decision,
        "action": decision.action.value,
        "confidence": decision.confidence,
        "rationale": decision.rationale,
        "requires_approval": True,
    }


# Which node prepares the side effect for each decision action. Exhaustive over
# DecisionAction; `test_graph_topology.py` asserts that it stays exhaustive.
ACTION_TO_PREPARE_NODE: dict[DecisionAction, str] = {
    DecisionAction.SUBMIT: "prepare_submission",
    DecisionAction.REQUEST_MORE_INFO: "prepare_info_request",
    DecisionAction.DENY_RISK: "prepare_denial",
}


def _route(state: CaseState) -> DecisionAction:
    """Conditional edge: return the decision action, not a node name.

    The router returns the domain value and `add_conditional_edges` is given the
    action -> node path_map. That keeps routing decisions expressed in the
    vocabulary of the problem, and means the graph picture LangGraph draws is
    labelled with the three outcomes rather than with duplicated node names.
    """
    return state["decision"].action


def prepare_submission(state: CaseState) -> dict[str, Any]:
    return {
        "proposed_action": {
            "server": "clinic-ops",
            "tool": "submit_prior_auth",
            "arguments": {"case_id": state["case_id"], "drug": state.get("drug", "")},
        }
    }


def prepare_info_request(state: CaseState) -> dict[str, Any]:
    return {
        "proposed_action": {
            "server": "clinic-ops",
            "tool": "draft_email",
            "arguments": {
                "to": "provider@clinic.example",
                "subject": "Additional documentation needed for prior authorization",
                "missing_fields": state["decision"].missing_fields,
            },
        }
    }


def prepare_denial(state: CaseState) -> dict[str, Any]:
    return {
        "proposed_action": {
            "server": "clinic-ops",
            "tool": "flag_denial_risk",
            "arguments": {
                "case_id": state["case_id"],
                "failing_fields": state["decision"].failing_fields,
            },
        }
    }


def human_approval(state: CaseState) -> dict[str, Any]:
    """Human-in-the-loop gate.

    Pauses the graph with `interrupt()`, surfacing the proposed action for
    review. Execution resumes only when a human supplies a decision via
    `Command(resume={"approved": bool, "reviewer": str})`.

    The resume payload is validated against `ReviewDecision` before it is
    trusted. This is the one node whose whole job is accepting input from
    outside the system, so it is the last place that should assume the input has
    the right shape: a bare `Command(resume=True)` raises a readable
    ValidationError here instead of an AttributeError three lines later.
    """
    decision: Decision = state["decision"]
    review = interrupt(
        {
            "case_id": state["case_id"],
            "proposed_decision": decision.action.value,
            "rationale": decision.rationale,
            "proposed_action": state.get("proposed_action", {}),
            "prompt": "Approve this prior-auth decision? Respond {'approved': bool, 'reviewer': str}.",
        }
    )
    verdict = ReviewDecision.from_resume(review)
    return {
        "approved": verdict.approved,
        "reviewer": verdict.reviewer,
        "final_status": "executed" if verdict.approved else "held_for_review",
    }


# --- Checkpointing ----------------------------------------------------------


@contextmanager
def sqlite_checkpointer(db_path: str) -> Iterator[SqliteSaver]:
    """A durable checkpointer backed by a SQLite file.

    `MemorySaver` keeps checkpoints in a process-local dict, so a thread paused
    at the approval gate is lost when the process exits. Prior auth is reviewed
    by a human on human timescales, which can be hours, so the paused thread has
    to outlive the process that created it. This saver writes each checkpoint to
    `db_path`; a later process opening the same file can resume the same
    `thread_id`. `tests/test_checkpointing.py` proves that across two separate
    saver instances and, in a subprocess, across two separate processes.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        yield SqliteSaver(conn, serde=PORT_SERDE)
    finally:
        conn.close()


# --- Graph builder ----------------------------------------------------------


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Construct and compile the prior-auth decision StateGraph.

    A checkpointer is required for the `interrupt()` gate to be resumable. When
    none is supplied an in-memory `MemorySaver` is used, which is fine for tests
    and demos but is NOT durable. Pass a `sqlite_checkpointer()` for a paused
    thread that survives the process.
    """
    builder = StateGraph(CaseState)

    builder.add_node("load_case", load_case)
    builder.add_node("policy_check", policy_check)
    builder.add_node("decide", decide)
    builder.add_node("prepare_submission", prepare_submission)
    builder.add_node("prepare_info_request", prepare_info_request)
    builder.add_node("prepare_denial", prepare_denial)
    builder.add_node("human_approval", human_approval)

    builder.add_edge(START, "load_case")
    builder.add_edge("load_case", "policy_check")
    builder.add_edge("policy_check", "decide")
    builder.add_conditional_edges(
        "decide",
        _route,
        {action.value: node for action, node in ACTION_TO_PREPARE_NODE.items()},
    )
    builder.add_edge("prepare_submission", "human_approval")
    builder.add_edge("prepare_info_request", "human_approval")
    builder.add_edge("prepare_denial", "human_approval")
    builder.add_edge("human_approval", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver(serde=PORT_SERDE))


def decide_case(case_id: str) -> dict[str, Any]:
    """Run a case up to the human-approval interrupt and return the decision.

    Convenience for the stub-mode outcome table: the decision is fully
    determined before the gate, so we read it from the interrupt payload without
    approving anything.
    """
    graph = build_graph()
    config = {"configurable": {"thread_id": f"decide-{case_id}"}}
    result = graph.invoke({"case_id": case_id}, config)
    interrupts = result.get("__interrupt__", [])
    if not interrupts:  # pragma: no cover - graph always interrupts
        raise RuntimeError("Graph did not reach the human-approval gate.")
    payload = interrupts[0].value
    return {
        "case_id": case_id,
        "action": payload["proposed_decision"],
        "rationale": payload["rationale"],
        "proposed_action": payload["proposed_action"],
    }


def run_case(case_id: str, *, approved: bool, reviewer: str = "test-reviewer") -> dict[str, Any]:
    """Run a case all the way through the approval gate with a supplied decision."""
    graph = build_graph()
    config = {"configurable": {"thread_id": f"run-{case_id}"}}
    graph.invoke({"case_id": case_id}, config)
    final = graph.invoke(
        Command(resume={"approved": approved, "reviewer": reviewer}), config
    )
    return final
