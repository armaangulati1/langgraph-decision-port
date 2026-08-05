"""Every proper noun in this repository is one somebody chose on purpose.

This is an allowlist, not a blocklist. Each token in the tree that looks like a
proper noun has to appear in one of the vocabularies below: the technical terms
the project uses, the third-party names it deliberately mentions, the clinical
terms the synthetic policies use, the fabricated person names in the synthetic
case notes, or the license boilerplate. Anything else fails the suite and names
itself in the failure message.

Why an allowlist. A blocklist can only catch what somebody already thought to
forbid, and it has to record the forbidden strings somewhere, which is its own
disclosure. An allowlist catches everything nobody has approved, and it never
has to write down a single thing it is trying to keep out. The cost is that
adding a genuinely new term means adding a line here, which is the point: a new
third-party name entering a public repository should be a deliberate edit.

Scope. The whole tree from the repository root, every text file regardless of
extension, not a hardcoded list of package directories and not only ``*.py``.
Tokens are split on every non-alphanumeric character, so multi-word, hyphenated,
dotted and possessive forms all decompose into individually checked words: a
name like "Foo-Bar Systems" or "foo.bar" fails on its first unapproved word.

This module excludes itself from the scan, because it is where the vocabularies
live. Reviewing this file is reviewing the vocabulary.

Every probe below carries a control that returns a positive, so the suite cannot
pass because the scanner was incapable of firing.

Known limitation, stated rather than papered over: a candidate is any token that
is not entirely lowercase, so an all-lowercase name (``acmehealth``) is out of
scope. Catching those needs a dictionary of ordinary English, which this does
not have. The controls below therefore test capitalized forms only, and the
lowercase gap has its own test recording it as a gap.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".dylib", ".png", ".jpg", ".pdf", ".zip", ".sqlite"}

# Escape sequences inside source strings would otherwise glue an "n" onto the
# next word and invent tokens that are not in the text at all.
_ESCAPE = re.compile(r"\\[nrt]")
# Split on everything that is not a letter or digit. Hyphens, dots, apostrophes
# and spaces are all separators, so compound names decompose into their parts.
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")


# --- Vocabulary 1: project, framework and tooling terms ---------------------

TECHNICAL_TERMS = {
    "A", "A1C", "ACTION", "ACTIONS", "ADDRESS", "AND", "API", "ASCII", "Additional",
    "Agents", "Agreement", "All", "Although", "Any", "Apply", "Approve",
    "AttributeError", "B", "BOTH", "Bare", "BaseCheckpointSaver", "BaseModel",
    "Behavior", "Borderline", "CI", "CONFIDENCE", "CONFIG", "Callable", "CaseState",
    "Chart", "Checking", "Checkpoint", "Checkpointing", "Claims", "Clearly", "Collect", "Command",
    "Conditional", "Confidence", "Confirmed", "Construct", "Convenience", "Coverage",
    "Currently", "DATA", "DENY", "DETERMINISTIC", "DIVERGENCE", "Decision",
    "DecisionAction", "Demo", "Despite", "Deterministic", "Deterministically",
    "Disagreements", "Documented", "Downstream", "Dropped", "Durability", "Durable",
    "E", "E501", "END", "Even", "Every", "Everything", "Exactly", "Execution",
    "Exhaustive", "Extractor", "F", "FIELDS", "Failed", "False", "Field",
    "FieldSpec", "FileNotFoundError", "For", "Four", "Graph", "Guards", "Has", "Here",
    "High", "Honesty", "House", "How", "However", "Human", "I", "IGNORECASE", "IN",
    "INFO", "IS", "Inputs", "Install", "It", "Iterator", "Its", "JsonPlusSerializer",
    "KNOWN", "Kept", "KeyError", "LANGGRAPH", "LLM", "Layout", "Limitations",
    "Load", "Locking", "MET", "MORE", "MSGPACK", "MULTILINE", "Make", "Meets",
    "MemorySaver", "Met", "Most", "Mutable", "N", "NAME", "NODE", "NOT", "NUM",
    "Naming", "No", "Nodes", "None", "Nothing", "OK", "On", "One", "Only", "Order",
    "Original", "PAUSE", "POLICIES", "POLICY", "PORT", "PREPARE", "PROVENANCE",
    "PYTHONPATH", "Package", "Pass", "Path", "Pauses", "Policy", "PolicyOutcome",
    "Port", "Predicate", "Present", "Prints", "Prior", "Production", "Provenance",
    "Putting", "Pytest", "Python", "README", "REQUEST", "REQUIRED", "REQUIRES",
    "RESULTS", "RESUME", "RISK", "ROOT", "Rather", "Read", "Reads", "Real",
    "Recommend", "Recorded", "Reproduce", "Request", "Requesting", "Required",
    "Requires", "Respond", "Result", "ReviewDecision", "Ruff", "Run", "RuntimeError",
    "S", "SATISFIED", "SDK", "SERDE", "START", "STRICT", "SUBMIT", "SUBPROCESS",
    "Scripts", "See", "Send", "Since", "So", "SqliteSaver", "Stash", "StateGraph",
    "StrEnum", "Strict", "Strong", "Stub", "TO", "TRUE", "That", "The", "There",
    "Therefore", "They", "This", "Today", "Topology", "Triage", "True", "Two", "Type",
    "Typed", "TypedDict", "UNCLEAR", "UP", "Unit", "Unknown", "VALID", "Validated",
    "ValidationError", "ValueError", "We", "What", "Whatever", "When", "Where",
    "Which", "While", "Why", "Windows", "Without", "Written", "X", "YES", "Yes",
}

# Third-party names that are deliberately present: the framework this port
# targets, the two drug brands the synthetic policies name, and the frameworks
# the README's claims boundary explicitly disclaims.
THIRD_PARTY_TERMS = {
    "Aimovig",
    "Humira",
    "LangGraph",
    "Mastra",
    "OpenAI",
    "Ozempic",
    "Pydantic",
    "SQLite",
}

# --- Vocabulary 2: clinical vocabulary used by the synthetic policies -------

CLINICAL_TERMS = {
    "BMI", "CCP", "Chronic", "DAS28", "DMARD", "DMARDs", "Diabetes", "Diagnosis",
    "Disease", "E11", "EHR", "Endocrinology", "Episodic", "G43", "GLP", "Glycemic",
    "Headache", "ICD", "Inflammatory", "Joint", "M0", "M05", "M06", "MTX", "Metformin",
    "Methotrexate", "Migraine", "Neurology", "Outpatient", "PA", "Patient",
    "Preventive", "RA", "RF", "T20", "T2D", "Triptan",
}

# --- Vocabulary 3: fabricated person names in the synthetic case notes ------
#
# Every one of these is invented. They exist because a prior-auth note without a
# patient name would not look like a prior-auth note.

SYNTHETIC_PERSON_NAMES = {
    "Alex", "Aria", "Aspen", "Avery", "Banks", "Bell", "Blair", "Blake", "Boone",
    "Brooks", "Cameron", "Casey", "Chen", "Cleo", "Cole", "Crane", "Dalton", "Drew",
    "Dunn", "Eden", "Ella", "Ellis", "Emery", "Faye", "Finch", "Finley", "Fox", "Gray",
    "Greta", "Hale", "Harper", "Hart", "Hazel", "Holland", "Indigo", "Iris", "Ivy",
    "Jade", "Jamie", "Jesse", "Jordan", "Kent", "Kim", "Knox", "Lane", "Lee", "Logan",
    "Lowe", "Luna", "Marlowe", "Marsh", "Mercer", "Mila", "Monroe", "Morgan", "Moss",
    "Nguyen", "Nolan", "Nora", "Nova", "Ortiz", "Park", "Parker", "Patel", "Phoenix",
    "Pierce", "Poole", "Price", "Quinn", "Reed", "Reese", "Reid", "Riley", "River",
    "Rivera", "Robin", "Rowan", "Sage", "Sam", "Santos", "Shaw", "Skyler", "Sloane",
    "Stella", "Stone", "Tate", "Taylor", "Torres", "Voss", "Wells", "Winter", "Wren",
    "Zoe",
}

# --- Vocabulary 4: the MIT license text and repository metadata -------------

LEGAL_AND_METADATA_TERMS = {
    "AN", "ANY", "ARISING", "AS", "AUTHORS", "Armaan", "BE", "BUT", "CLAIM",
    "CONNECTION", "CONTRACT", "COPYRIGHT", "Copyright", "DAMAGES", "DEALINGS", "DS",
    "EVENT", "EXPRESS", "FITNESS", "FOR", "FROM", "Gulati", "HOLDERS", "IMPLIED",
    "INCLUDING", "KIND", "LIABILITY", "LIABLE", "LIMITED", "License", "MERCHANTABILITY",
    "MIT", "NO", "NONINFRINGEMENT", "OF", "OR", "OTHER", "OTHERWISE", "OUT",
    "PARTICULAR", "PROVIDED", "PURPOSE", "Permission", "SHALL", "SOFTWARE", "Software",
    "Store", "THE", "TORT", "USE", "WARRANTIES", "WARRANTY", "WHETHER", "WITH",
    "WITHOUT",
}

ALLOWED = (
    TECHNICAL_TERMS
    | THIRD_PARTY_TERMS
    | CLINICAL_TERMS
    | SYNTHETIC_PERSON_NAMES
    | LEGAL_AND_METADATA_TERMS
)


def _proper_noun_candidates(text: str) -> set[str]:
    """Tokens that are not entirely lowercase, which is every name-shaped word."""
    return {t for t in _TOKEN.findall(_ESCAPE.sub(" ", text)) if not t.islower()}


def unapproved_tokens(text: str) -> set[str]:
    """The check itself, exposed so the controls below can exercise it directly."""
    return _proper_noun_candidates(text) - ALLOWED


def _text_files() -> list[Path]:
    found: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if any(part.endswith(".egg-info") for part in path.parts):
            continue  # untracked build output, not part of the repository
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if path.name == Path(__file__).name:
            continue  # holds the vocabularies, by construction
        found.append(path)
    return sorted(found)


# --- The scan ---------------------------------------------------------------


def test_no_unapproved_proper_noun_anywhere_in_the_tree():
    offenders: dict[str, set[str]] = {}
    for path in _text_files():
        try:
            found = unapproved_tokens(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:  # pragma: no cover - no binaries are tracked
            continue
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert not offenders, (
        "Unapproved proper nouns found. If each one belongs in a public "
        f"repository, add it to a vocabulary in {Path(__file__).name}: {offenders}"
    )


# --- Controls: the scanner must be able to return a positive ----------------


@pytest.mark.parametrize(
    ("shape", "sample"),
    [
        ("single word", "Built for Cyberdyne this quarter."),
        ("multi word", "Delivered to Aperture Science Laboratories."),
        ("hyphenated", "A pilot with Weyland-Yutani."),
        ("dotted domain", "See Tyrell.corp for details."),
        ("possessive", "Following Umbrella's onboarding."),
        ("inside json", '{"partner": "Initech", "stage": "pilot"}'),
        ("inside a python string", 'TARGET = "Soylent"  # note'),
        ("escaped newline neighbour", 'print("done\\nOscorp handoff")'),
        ("all caps", "SHIPPED TO MOMCORP TODAY."),
        ("trailing digits", "Deployed on Hooli9 last week."),
    ],
)
def test_the_scanner_flags_an_unapproved_name(shape, sample):
    assert unapproved_tokens(sample), shape


def test_the_scanner_does_not_flag_the_approved_vocabulary():
    approved = "LangGraph and Pydantic route a DAS28 case for Humira."
    assert not unapproved_tokens(approved)


def test_an_all_lowercase_name_is_a_known_gap_not_a_silent_pass():
    """Recorded as a limitation so nobody reads a pass as full coverage."""
    assert not unapproved_tokens("shipped with acmehealth last quarter")


def test_the_scanner_reaches_the_repository_root():
    """A guard that never reads the root is how a root-level file survives one."""
    names = {p.name for p in _text_files()}
    assert {"pyproject.toml", "README.md", ".gitignore"} <= names


def test_the_scanner_reaches_non_python_files():
    suffixes = {p.suffix for p in _text_files()}
    assert {".toml", ".md", ".json", ".jsonl", ".yml"} <= suffixes


def test_the_scanner_reads_the_synthetic_data_and_the_provenance_records():
    scanned = {str(p.relative_to(ROOT)) for p in _text_files()}
    assert "data/cases/case-001.json" in scanned
    assert "data/provenance/original_agent_runs.redacted.jsonl" in scanned


def test_the_vocabularies_do_not_overlap_with_each_other():
    """Overlap means a term is approved for two different reasons, which hides one."""
    groups = {
        "technical": TECHNICAL_TERMS,
        "third-party": THIRD_PARTY_TERMS,
        "clinical": CLINICAL_TERMS,
        "person names": SYNTHETIC_PERSON_NAMES,
        "legal": LEGAL_AND_METADATA_TERMS,
    }
    for left, left_terms in groups.items():
        for right, right_terms in groups.items():
            if left < right:
                assert not left_terms & right_terms, (left, right, left_terms & right_terms)


def test_every_approved_term_is_actually_used():
    """A vocabulary that outgrows the repository stops being a review surface."""
    corpus = " ".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in _text_files()
    )
    used = _proper_noun_candidates(corpus)
    unused = ALLOWED - used
    assert not unused, f"approved but never used, so delete: {sorted(unused)}"
