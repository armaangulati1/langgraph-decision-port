"""Durability of a thread paused at the human-approval gate.

The README claims the SQLite saver makes a paused thread outlive the process
that created it. That claim is worth exactly as much as its negative control, so
this module asserts both directions: the SQLite saver resumes a thread from a
fresh saver instance and from a fresh *process*, and `MemorySaver` does not.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from langgraph_port.graph import PORT_SERDE, build_graph, sqlite_checkpointer
from langgraph_port.state import Decision

ROOT = Path(__file__).resolve().parent.parent
CONFIG = {"configurable": {"thread_id": "durable-case-001"}}


def _pause_at_gate(graph):
    state = graph.invoke({"case_id": "case-001"}, CONFIG)
    assert "__interrupt__" in state, "expected the graph to pause at the gate"
    return state


def test_sqlite_saver_resumes_from_a_second_saver_instance(tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")

    with sqlite_checkpointer(db) as saver:
        _pause_at_gate(build_graph(saver))

    # Everything above is gone: new saver, new connection, new compiled graph.
    with sqlite_checkpointer(db) as saver:
        final = build_graph(saver).invoke(
            Command(resume={"approved": True, "reviewer": "dr-a"}), CONFIG
        )

    assert final["final_status"] == "executed"
    assert final["reviewer"] == "dr-a"


def test_sqlite_saver_writes_a_file_that_is_not_empty(tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    with sqlite_checkpointer(str(db)) as saver:
        _pause_at_gate(build_graph(saver))
    assert db.exists() and db.stat().st_size > 0


def test_sqlite_saver_round_trips_the_pydantic_decision(tmp_path):
    """The Decision in state must survive serialization, not just construction."""
    db = str(tmp_path / "checkpoints.sqlite")
    with sqlite_checkpointer(db) as saver:
        _pause_at_gate(build_graph(saver))

    with sqlite_checkpointer(db) as saver:
        snapshot = build_graph(saver).get_state(CONFIG)

    decision = snapshot.values["decision"]
    assert isinstance(decision, Decision), type(decision)
    assert decision.action.value == "submit"


def test_memory_saver_loses_the_thread_the_negative_control():
    """Without this, the durability claim above proves nothing.

    A second MemorySaver sees no history for the same thread_id, so the resume
    has nothing to resume: the graph restarts from an empty state and dies in
    `load_case` for want of a case_id.
    """
    _pause_at_gate(build_graph(MemorySaver(serde=PORT_SERDE)))

    fresh = build_graph(MemorySaver(serde=PORT_SERDE))
    assert fresh.get_state(CONFIG).values == {}
    with pytest.raises(KeyError, match="case_id"):
        fresh.invoke(Command(resume={"approved": True, "reviewer": "dr-a"}), CONFIG)


_RESUME_IN_SUBPROCESS = """
import json, sys
sys.path.insert(0, {root!r})
from langgraph.types import Command
from langgraph_port.graph import build_graph, sqlite_checkpointer

with sqlite_checkpointer({db!r}) as saver:
    final = build_graph(saver).invoke(
        Command(resume={{"approved": False, "reviewer": "dr-b"}}),
        {config!r},
    )
print(json.dumps({{"final_status": final["final_status"], "reviewer": final["reviewer"]}}))
"""


def test_a_separate_process_resumes_the_paused_thread(tmp_path):
    """The claim is durability across processes, so cross the process boundary."""
    db = str(tmp_path / "checkpoints.sqlite")
    with sqlite_checkpointer(db) as saver:
        _pause_at_gate(build_graph(saver))

    script = textwrap.dedent(
        _RESUME_IN_SUBPROCESS.format(root=str(ROOT), db=db, config=CONFIG)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {"final_status": "held_for_review", "reviewer": "dr-b"}


def test_serializer_allowlist_names_both_project_types():
    """Strict msgpack mode refuses types that are not named explicitly."""
    allowed = PORT_SERDE._allowed_msgpack_modules
    assert allowed is not True, "an unrestricted allowlist defeats strict mode"
    flattened = {tuple(entry) for entry in allowed}
    assert ("langgraph_port.state", "Decision") in flattened
    assert ("langgraph_port.state", "DecisionAction") in flattened
