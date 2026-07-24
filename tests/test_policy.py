"""Unit tests for the deterministic extractor and rule engine."""

from __future__ import annotations

from langgraph_port.policy import evaluate, extract_fields, policy_for


def _ra():
    return policy_for("rheumatoid arthritis")


def test_extract_handles_trailing_period_on_score():
    note = "Today's DAS28 score: 4.8. Requesting continuation."
    vals = extract_fields(note, _ra())
    assert vals["das28_score"] == 4.8  # not 4.8. -> ValueError


def test_missing_field_routes_to_request_more_info():
    note = (
        "Diagnosis: rheumatoid arthritis (ICD-10 M06.9). Disease duration: 14 months. "
        "Failed conventional DMARDs: 2. Methotrexate trial: 16 weeks."
    )  # no DAS28
    outcome = evaluate(extract_fields(note, _ra()), _ra())
    assert outcome.action == "request-more-info"
    assert "das28_score" in outcome.missing_fields


def test_all_present_but_threshold_fails_denies():
    note = (
        "Diagnosis: rheumatoid arthritis (ICD-10 M06.9). Disease duration: 14 months. "
        "Failed conventional DMARDs: 2. Methotrexate trial: 16 weeks. DAS28 score: 2.4."
    )
    outcome = evaluate(extract_fields(note, _ra()), _ra())
    assert outcome.action == "deny-risk"
    assert "das28_score" in outcome.failing_fields


def test_all_pass_submits():
    note = (
        "Diagnosis: rheumatoid arthritis (ICD-10 M06.9). Disease duration: 14 months. "
        "Failed conventional DMARDs: 2. Methotrexate trial: 16 weeks. DAS28 score: 4.8."
    )
    outcome = evaluate(extract_fields(note, _ra()), _ra())
    assert outcome.action == "submit"
    assert not outcome.missing_fields and not outcome.failing_fields


def test_suspected_diagnosis_is_not_confirmed():
    note = (
        "Inflammatory arthritis suspected. Disease duration: 7 months. "
        "Failed conventional DMARDs: 2. Methotrexate trial: 12 weeks. DAS28 score: 3.5."
    )
    vals = extract_fields(note, _ra())
    assert vals["diagnosis_confirmed"] is None


def test_zero_count_is_present_not_missing():
    # Migraine preventive_trial_failed: 0 must be extracted as present (fails
    # threshold -> deny), never treated as a missing field.
    specs = policy_for("chronic migraine")
    note = (
        "Diagnosis: chronic migraine (G43.7). Migraine headache days per month: 18. "
        "Failed triptan trials: 2. Failed preventive medication trials: 0."
    )
    vals = extract_fields(note, specs)
    assert vals["preventive_trial_failed"] == 0.0
    assert evaluate(vals, specs).action == "deny-risk"
