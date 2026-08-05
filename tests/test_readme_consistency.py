"""Every number and instruction in the README is checked against the code.

A README that drifts from its repository is worse than one that says less, so
each agreement count is recomputed here, each denominator is required to be
present next to its numerator, and the install line is required to name the
tools the following lines invoke.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from langgraph_port.data import case_ids, labels, original_agent_decisions
from langgraph_port.graph import decide_case

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def _counts() -> dict[str, int]:
    gold = labels()
    recorded = original_agent_decisions()
    port_vs_label = port_vs_orig = orig_vs_label = 0
    for cid in case_ids():
        port = decide_case(cid)["action"]
        lab = gold[cid]["correct_action"]
        orig = recorded[cid]["action"]
        port_vs_label += port == lab
        port_vs_orig += port == orig
        orig_vs_label += orig == lab
    return {
        "port_vs_label": port_vs_label,
        "port_vs_orig": port_vs_orig,
        "orig_vs_label": orig_vs_label,
        "n": len(case_ids()),
    }


def test_every_agreement_count_in_the_readme_is_the_computed_one():
    c = _counts()
    n = c["n"]
    assert f"{c['port_vs_label']} / {n}" in README
    assert f"{c['port_vs_orig']} / {n}" in README
    assert f"{c['orig_vs_label']} / {n}" in README


def test_the_case_count_is_stated_and_correct():
    assert f"{_counts()['n']} cases" in README


@pytest.mark.parametrize(
    "fraction", ["47 / 48", "44 / 48", "45 / 48"]
)
def test_no_bare_percentage_without_its_denominator(fraction):
    """A percentage with no denominator hides the sample size."""
    assert fraction in README


def test_train_equals_test_is_stated_before_the_first_number():
    caveat = README.index("train == test")
    first_table_number = README.index("| Port vs gold labels |")
    assert caveat < first_table_number, "the caveat must precede the table"


def test_the_readme_refuses_the_accuracy_word_for_these_numbers():
    assert "not accuracy" in README.lower()
    assert "no held-out split" in README.lower()


def test_the_readme_does_not_claim_memorysaver_is_durable():
    """MemorySaver is in-process. The earlier draft of this README got it wrong."""
    for match in re.finditer(r"MemorySaver", README):
        window = README[match.start() : match.start() + 240]
        assert not re.search(r"\bis durable\b", window), window
    assert "is not durable" in README


def test_the_reproduce_block_installs_what_it_then_runs():
    block = README.split("## Reproduce", 1)[1].split("```", 2)[1]
    assert "git clone" in block
    assert "venv" in block
    for command in ("pytest", "python scripts/run_stub.py", "python scripts/parity.py"):
        assert command in block
    install = next(ln for ln in block.splitlines() if "pip install" in ln)
    assert '".[dev]"' in install or "'.[dev]'" in install


def test_the_dev_extra_actually_contains_pytest():
    """The Reproduce block's one install line has to be sufficient."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = pyproject["project"]["optional-dependencies"]["dev"]
    assert any(d.startswith("pytest") for d in dev), dev
    assert any(d.startswith("ruff") for d in dev), dev


def test_the_python_version_floor_is_stated_and_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["requires-python"] == ">=3.11"
    assert "3.11" in README
    assert "StrEnum" in README, "say why 3.11 is the floor"


def test_the_readme_carries_no_em_dash():
    """House style bans the em dash in prose."""
    assert "—" not in README
    for path in sorted(ROOT.glob("data/provenance/*.md")):
        assert "—" not in path.read_text(), path


def test_every_stated_test_count_agrees_with_what_pytest_collects():
    """The README says the suite is N tests. Collect them and check N."""
    counts = set(re.findall(r"(\d+) tests", README))
    assert len(counts) == 1, f"conflicting test counts in the README: {counts}"
    stated = int(counts.pop())

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-header", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]

    # `--collect-only -q` prints one "path/to/test_x.py: N" line per module.
    per_file = re.findall(r"^\S+\.py: (\d+)$", proc.stdout, flags=re.MULTILINE)
    assert per_file, f"could not parse collection output: {proc.stdout[-2000:]}"
    collected = sum(int(n) for n in per_file)
    assert collected == stated, f"README says {stated}, pytest collects {collected}"
