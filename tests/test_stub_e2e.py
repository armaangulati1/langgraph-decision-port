"""Stub-mode end-to-end: every synthetic case routed deterministically.

The port agrees with 47 of the 48 labels. That is a regression test on
`policy.py` and NOT an accuracy result: the rule table was transcribed from the
same synthetic policy text the cases and the labels were built from, so
train == test and near-total agreement is expected by construction. Locking the
number down here is still worth doing, because it makes any accidental change to
the extractor or the rule order fail immediately.

The single divergence (case-045) is the part that carries information, and it is
asserted explicitly: the note reads "episodic migraine without chronic migraine
features", a documented-but-wrong diagnosis that the LLM labeler treated as
present-and-failing (deny-risk) but that the deterministic extractor reads as an
unconfirmed chronic diagnosis (request-more-info). This is the intended
stub-vs-LLM boundary, not a bug.
"""

from __future__ import annotations

import pytest

from langgraph_port.data import case_ids, labels
from langgraph_port.graph import decide_case

# The one case where deterministic extraction differs from the LLM label.
KNOWN_DIVERGENCE = {"case-045"}

_labels = labels()


@pytest.mark.parametrize("case_id", case_ids())
def test_case_matches_label_or_known_divergence(case_id):
    action = decide_case(case_id)["action"]
    expected = _labels[case_id]["correct_action"]
    if case_id in KNOWN_DIVERGENCE:
        assert action != expected  # documented divergence
    else:
        assert action == expected, f"{case_id}: got {action}, expected {expected}"


def test_overall_label_agreement_is_47_of_48():
    # Agreement, not accuracy. See the module docstring.
    correct = sum(
        decide_case(cid)["action"] == _labels[cid]["correct_action"]
        for cid in case_ids()
    )
    assert correct == 47
    assert len(case_ids()) == 48


def test_every_action_is_a_valid_outcome():
    valid = {"submit", "request-more-info", "deny-risk"}
    for cid in case_ids():
        assert decide_case(cid)["action"] in valid


def test_case_045_divergence_is_specifically_request_more_info():
    # Guards against silently "fixing" the divergence by overfitting the parser.
    assert decide_case("case-045")["action"] == "request-more-info"
    assert _labels["case-045"]["correct_action"] == "deny-risk"
