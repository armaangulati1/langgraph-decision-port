"""Deterministic policy engine for the prior-auth decision port.

This module re-implements, as pure deterministic logic, the required-field and
threshold checks that the original clinical-ops-copilot agent performed with an
LLM extractor plus a deterministic guardrail. Here the *whole* path is
deterministic: a regex extractor pulls structured values out of the (structured,
synthetic) clinical note, and a rule table decides the outcome. No API calls.

The three payer policies below are transcribed by hand from the synthetic case
files' `payer_policy.rules` text. They are demonstration policies, not any real
payer's criteria.

That transcription is why the label-agreement number in the README is reported
as agreement and not as accuracy. The cases were generated from these same
rules, the labels restate the same numeric comparisons, and this table encodes
them a third time, so there is no held-out split anywhere. A rule engine
transcribed from the rules scores near 100% on cases generated from those rules
by construction. The number is a transcription-fidelity check on this module,
which is a useful regression test and is not evidence about clinical accuracy.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

# A number, without swallowing a trailing sentence period ("DAS28 score: 4.8.").
_NUM = r"(\d+(?:\.\d+)?)"


@dataclass(frozen=True)
class FieldSpec:
    """One required policy field: how to extract it and whether it passes."""

    name: str
    requirement: str  # human-readable, for rationale + README
    # Extractor returns a float for numeric fields, True for a satisfied
    # diagnosis flag, or None when the field is absent from the note.
    extract: Callable[[str], float | bool | None]
    # Predicate on a *present* value; True means the threshold is satisfied.
    passes: Callable[[float | bool], bool]


def _numeric(pattern: str) -> Callable[[str], float | None]:
    rx = re.compile(pattern, re.IGNORECASE)

    def _f(note: str) -> float | None:
        m = rx.search(note)
        return float(m.group(1)) if m else None

    return _f


def _ra_diagnosis(note: str) -> bool | None:
    # Confirmed only when RA is named as the diagnosis AND an M05/M06 ICD code
    # is present. "inflammatory arthritis suspected" is deliberately not enough.
    if re.search(r"Diagnosis:\s*rheumatoid arthritis", note, re.IGNORECASE) and re.search(
        r"M0[56]", note
    ):
        return True
    return None


def _chronic_migraine_diagnosis(note: str) -> bool | None:
    if re.search(r"Diagnosis:\s*chronic migraine", note, re.IGNORECASE) or "G43.7" in note:
        return True
    return None


# --- Policy registry, keyed by the case's `condition` string. ---------------

POLICIES: dict[str, tuple[FieldSpec, ...]] = {
    "rheumatoid arthritis": (
        FieldSpec(
            "diagnosis_confirmed",
            "confirmed RA (ICD-10 M05/M06)",
            _ra_diagnosis,
            lambda v: v is True,
        ),
        FieldSpec(
            "disease_duration_months",
            "disease duration >= 6 months",
            _numeric(rf"Disease duration:\s*{_NUM}\s*months"),
            lambda v: v >= 6,
        ),
        FieldSpec(
            "failed_dmards",
            "failure of >= 2 conventional DMARDs",
            _numeric(rf"Failed conventional DMARDs:\s*{_NUM}"),
            lambda v: v >= 2,
        ),
        FieldSpec(
            "das28_score",
            "DAS28 >= 3.2",
            _numeric(rf"DAS28 score:\s*{_NUM}"),
            lambda v: v >= 3.2,
        ),
        FieldSpec(
            "methotrexate_trial_weeks",
            "methotrexate trial >= 12 weeks",
            _numeric(rf"Methotrexate trial:\s*{_NUM}\s*weeks"),
            lambda v: v >= 12,
        ),
    ),
    "type 2 diabetes": (
        FieldSpec(
            "diabetes_duration_years",
            "documented type 2 diabetes diagnosis",
            _numeric(rf"Diabetes duration:\s*{_NUM}\s*years"),
            lambda v: True,  # presence only
        ),
        FieldSpec(
            "a1c_percent",
            "most recent A1C >= 7.0%",
            _numeric(rf"A1C:\s*{_NUM}\s*%"),
            lambda v: v >= 7.0,
        ),
        FieldSpec(
            "metformin_trial_months",
            "metformin trial >= 3 months",
            _numeric(rf"Metformin trial:\s*{_NUM}\s*months"),
            lambda v: v >= 3,
        ),
        FieldSpec(
            "bmi",
            "BMI recorded",
            _numeric(rf"BMI:\s*{_NUM}"),
            lambda v: True,  # presence only
        ),
    ),
    "chronic migraine": (
        FieldSpec(
            "migraine_days_per_month",
            ">= 15 migraine days per month",
            _numeric(rf"Migraine headache days per month:\s*{_NUM}"),
            lambda v: v >= 15,
        ),
        FieldSpec(
            "chronic_migraine_diagnosis",
            "chronic migraine diagnosis",
            _chronic_migraine_diagnosis,
            lambda v: v is True,
        ),
        FieldSpec(
            "failed_triptans",
            "failure of >= 2 triptans",
            _numeric(rf"Failed triptan trials:\s*{_NUM}"),
            lambda v: v >= 2,
        ),
        FieldSpec(
            "preventive_trial_failed",
            "failure of >= 1 preventive medication",
            _numeric(rf"Failed preventive medication trials:\s*{_NUM}"),
            lambda v: v >= 1,
        ),
    ),
}


def policy_for(condition: str) -> tuple[FieldSpec, ...]:
    if condition not in POLICIES:
        raise KeyError(f"No policy registered for condition {condition!r}")
    return POLICIES[condition]


def extract_fields(note: str, specs: tuple[FieldSpec, ...]) -> dict[str, float | bool | None]:
    """Deterministically extract each required field from the note."""
    return {spec.name: spec.extract(note) for spec in specs}


@dataclass(frozen=True)
class PolicyOutcome:
    """Result of applying the policy: the decision plus the reasons for it."""

    action: str  # "submit" | "request-more-info" | "deny-risk"
    missing_fields: tuple[str, ...]
    failing_fields: tuple[str, ...]
    rationale: str


def evaluate(
    extracted: dict[str, float | bool | None],
    specs: tuple[FieldSpec, ...],
) -> PolicyOutcome:
    """Apply the deterministic decision rule.

    Order mirrors the original agent's guardrail: a required field that is
    absent routes to request-more-info *before* any threshold is judged; only
    when every field is present do failing thresholds produce a deny-risk.
    """
    by_name = {s.name: s for s in specs}
    missing = tuple(s.name for s in specs if extracted[s.name] is None)
    if missing:
        return PolicyOutcome(
            action="request-more-info",
            missing_fields=missing,
            failing_fields=(),
            rationale=(
                "Required field(s) missing or unverifiable from the note: "
                + ", ".join(missing)
                + ". Requesting additional documentation."
            ),
        )
    failing = tuple(
        name for name, val in extracted.items() if not by_name[name].passes(val)  # type: ignore[arg-type]
    )
    if failing:
        reasons = "; ".join(f"{by_name[n].requirement} not met" for n in failing)
        return PolicyOutcome(
            action="deny-risk",
            missing_fields=(),
            failing_fields=failing,
            rationale=f"All required fields present but policy criteria not met: {reasons}.",
        )
    return PolicyOutcome(
        action="submit",
        missing_fields=(),
        failing_fields=(),
        rationale="All required fields present and every policy threshold satisfied.",
    )
