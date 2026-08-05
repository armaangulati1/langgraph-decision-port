"""The compiled graph must have the expected nodes, edges, and 3-way routing."""

from __future__ import annotations

import pytest

from langgraph_port.graph import ACTION_TO_PREPARE_NODE, _route, build_graph
from langgraph_port.state import Decision, DecisionAction


def _drawable():
    return build_graph().get_graph()


def test_all_nodes_present():
    node_ids = set(_drawable().nodes)
    expected = {
        "load_case",
        "policy_check",
        "decide",
        "prepare_submission",
        "prepare_info_request",
        "prepare_denial",
        "human_approval",
    }
    assert expected <= node_ids


def test_linear_spine_edges():
    edges = {(e.source, e.target) for e in _drawable().edges}
    assert ("load_case", "policy_check") in edges
    assert ("policy_check", "decide") in edges


def test_decide_fans_out_to_three_prepare_nodes():
    edges = {(e.source, e.target) for e in _drawable().edges}
    targets = {t for s, t in edges if s == "decide"}
    assert {"prepare_submission", "prepare_info_request", "prepare_denial"} <= targets


def test_all_prepare_nodes_funnel_into_human_approval():
    edges = {(e.source, e.target) for e in _drawable().edges}
    for prep in ("prepare_submission", "prepare_info_request", "prepare_denial"):
        assert (prep, "human_approval") in edges


def test_route_table_is_exhaustive_over_the_action_enum():
    """A new DecisionAction with no prepare node must fail here, not at runtime."""
    assert set(ACTION_TO_PREPARE_NODE) == set(DecisionAction)


def test_route_table_targets_are_real_nodes():
    node_ids = set(_drawable().nodes)
    assert set(ACTION_TO_PREPARE_NODE.values()) <= node_ids


@pytest.mark.parametrize("action", sorted(DecisionAction, key=lambda a: a.value))
def test_router_returns_the_action_not_a_node_name(action):
    decision = Decision(
        action=action, confidence=1.0, rationale="rationale long enough to validate"
    )
    assert _route({"decision": decision}) is action


def test_conditional_edge_labels_are_the_three_outcomes():
    """The rendered graph should read in the vocabulary of the problem."""
    labels = {e.data for e in _drawable().edges if e.source == "decide" and e.conditional}
    assert labels == {a.value for a in DecisionAction}, labels
