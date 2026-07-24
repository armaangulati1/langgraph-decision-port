"""The compiled graph must have the expected nodes, edges, and 3-way routing."""

from __future__ import annotations

from langgraph_port.graph import build_graph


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
