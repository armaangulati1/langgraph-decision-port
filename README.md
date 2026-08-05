# langgraph-decision-port

A **LangGraph** re-implementation of a prior-authorization decision flow, with a
**human-in-the-loop approval gate** and a **durable checkpointer**. The decision
logic is ported from my own `clinical-ops-copilot` agent; here it is expressed as
a proper `StateGraph` with typed state, conditional edges for the three outcomes,
and an `interrupt()` checkpoint where a human signs off before anything acts.

Demo-scope sketch. All data is synthetic and self-authored. The graph runs in a
**fully deterministic stub mode** (no API calls), which is what the tests and CI
exercise.

## What it does, in 60 seconds

A prior-auth request (a clinical note plus a payer policy) enters the graph. The
graph extracts the required fields, checks them against the policy, and routes to
one of three outcomes:

- **submit.** Every required field is present and every threshold is met.
- **request-more-info.** A required field is missing or unverifiable, so it
  drafts a note back to the provider instead of guessing.
- **deny-risk.** All fields are present but a policy threshold is not met.

Whatever it decides, it **stops and waits for a human** before acting. A person
approves or rejects; only then does the proposed action get marked executed. That
pause is the whole point of the human-in-the-loop design.

## Why this exists

The original `clinical-ops-copilot` agent implemented this flow as an LLM
extractor plus a deterministic guardrail, wired together with hand-rolled control
flow. This project re-expresses the same decision path as a LangGraph
`StateGraph` to show the flow as an explicit graph: named nodes, typed state
channels, conditional fan-out, and a first-class human-in-the-loop interrupt. It
is a **port of an existing flow**, not a new capability.

## The graph

```
              +-----------+
   START ---> | load_case |         load synthetic case: note + payer policy
              +-----------+
                    |
                    v
             +--------------+
             | policy_check |        deterministic extract + required-field /
             +--------------+        threshold evaluation  (no API calls)
                    |
                    v
               +--------+
               | decide |            build + validate a Decision into state
               +--------+
                    |
        conditional fan-out on Decision.action
       /            |               \
      v             v                v
+------------+ +-----------------+ +--------------+
| prepare_   | | prepare_info_   | | prepare_     |
| submission | | request         | | denial       |
+------------+ +-----------------+ +--------------+
       \            |                /
        \           v               /
          +------------------------+
          |     human_approval     |  <-- interrupt(): PAUSE for a human
          +------------------------+
                    |
              approve / reject
                    |
                    v
                   END
```

Nodes: `load_case`, `policy_check`, `decide`, `prepare_submission`,
`prepare_info_request`, `prepare_denial`, `human_approval`. The conditional edge
after `decide` is the three-way router; all three `prepare_*` nodes funnel back
into the single approval gate.

The router returns a `DecisionAction`, not a node name, and the `path_map` is the
action-to-node table in `graph.py`. So the routing decision stays in the
vocabulary of the problem, the rendered graph is labelled with the three
outcomes, and a new action that nobody wired up fails a topology test instead of
silently falling through.

## How the human-in-the-loop gate works

`human_approval` calls LangGraph's `interrupt()` with the proposed decision and
action. That **suspends the graph** and surfaces the payload to the caller. A
human resumes it with:

```python
from langgraph.types import Command
graph.invoke(Command(resume={"approved": True, "reviewer": "dr-a"}), config)
```

On resume, the node records `final_status = "executed"` (approved) or
`"held_for_review"` (rejected). Nothing downstream runs before that resume, so
the approval is a real gate rather than a log line. See `tests/test_interrupt.py`.

The resume payload is validated against a Pydantic `ReviewDecision` before it is
trusted. The approval gate is the only point where data from outside the system
enters graph state, so a bare `Command(resume=True)` produces a readable
`ValidationError` instead of an `AttributeError` inside the node.

## Durable checkpointing

A paused prior-auth case waits on a human, and humans take hours. The thread
therefore has to outlive the process that created it.

`build_graph()` defaults to `MemorySaver` because it needs no files, but
`MemorySaver` keeps checkpoints in a process-local dict and **is not durable**: a
thread paused at the gate dies with the process. For the durable path, pass the
SQLite saver:

```python
from langgraph_port.graph import build_graph, sqlite_checkpointer

with sqlite_checkpointer("checkpoints.sqlite") as saver:
    graph = build_graph(saver)
    config = {"configurable": {"thread_id": "case-001"}}
    graph.invoke({"case_id": "case-001"}, config)   # pauses at the gate
# process may now exit; the paused thread is on disk
```

`tests/test_checkpointing.py` proves this twice: once across two separate saver
instances over the same file, and once by resuming in a **separate subprocess**
that never saw the first invocation. The same test asserts the opposite for
`MemorySaver`, so the durability claim has a negative control.

Putting a Pydantic model in graph state means the checkpointer has to
deserialize a project-defined type. LangGraph's default serializer permits that
with a warning and refuses it under `LANGGRAPH_STRICT_MSGPACK=true`, so the port
names `Decision` and `DecisionAction` in an explicit `allowed_msgpack_modules`
allowlist. CI runs the suite a second time with strict mode on.

## Honesty architecture: stub mode vs live

- **Stub mode (default, tested, CI):** `policy_check` extracts fields with a
  deterministic regex extractor and `decide` applies a fixed rule table
  (`langgraph_port/policy.py`). No model, no key, no network. The `confidence`
  field is a fixed constant (1.0), not a model probability, and is labeled as
  such.
- **No live LLM extraction node is claimed or run here.** The original agent's
  LLM extraction stays in the original repo. This port's contribution is the
  graph structure and the deterministic decision path, so the comparison against
  the original agent is done against its recorded runs, below, not by running an
  LLM inside this repo.

## Behavior checks (agreement counts, not accuracy)

**Read this paragraph before the tables.** The rule table in `policy.py` was
transcribed by hand from the synthetic cases' own `payer_policy.rules` text. The
gold labels restate the same numeric comparisons. **There is no held-out split
anywhere in this repo: train == test.** A regex-plus-threshold engine
transcribed from the rules, evaluated on cases generated from those rules,
scores near 100% by construction. So the label number below is a
transcription-fidelity regression test on `policy.py`, and it is not evidence
that this rule engine is clinically accurate or that it is better than an LLM.
It is reported because the *disagreements* are the interesting part.

The synthetic set is 48 cases across three payer policies (rheumatoid arthritis /
Humira, type-2 diabetes / Ozempic, chronic migraine / Aimovig), each with a
gold label.

| comparison | agreement | what it is |
|---|---|---|
| Port vs gold labels | 47 / 48 (97.9%) | train == test; a regression test on `policy.py` |
| Port vs original agent's recorded runs | 44 / 48 (91.7%) | two systems given the same policy text, landing on the same action |
| Original agent vs gold labels | 45 / 48 (93.8%) | same train == test caveat; the labels encode the same rules |

None of these three numbers is a held-out accuracy figure, and the port being
"closer to the labels" than the LLM is an artifact of the port and the labels
being two transcriptions of one rule set. Written out: 47 > 45 here means the
transcription is faithful, and it does not mean a rule engine beats an LLM.

### The one label divergence, which is the part worth reading

**case-045.** Its note reads *"episodic migraine without chronic migraine
features."* The LLM labeler treated that as a *documented-but-wrong* diagnosis
(present, fails the chronic requirement -> **deny-risk**). The deterministic
regex extractor cannot make that semantic call: it sees no confirmed chronic
diagnosis and routes to **request-more-info**. A regex reads presence; an LLM
reads meaning. The test suite asserts this divergence explicitly rather than
papering over it (`tests/test_stub_e2e.py`), so nobody can quietly "fix" it by
overfitting the parser.

### Provenance of the original-agent numbers

The recorded decisions come from
`data/provenance/original_agent_runs.redacted.jsonl`, committed in this repo:
48 records, model `claude-sonnet-4-5`, run 2026-06-23, zero errors, with each
record's token usage, latency, tool-call sequence and full rationale text.

The original repository writes those logs to a `data/runs/` directory that is
**gitignored there**, so that path is not browsable and citing it would send a
reader to a dead end. The fields needed to check the comparison are therefore
committed here instead. `data/provenance/README.md` lists exactly what was kept
and what was dropped, and `tests/test_provenance.py` asserts the file's shape and
that the parity script reads its actions from it rather than from a
hand-maintained summary.

## Reproduce

Requires **Python 3.11 or newer** (`langgraph_port/state.py` uses
`enum.StrEnum`). On 3.10 or older the import fails.

```bash
git clone https://github.com/armaangulati1/langgraph-decision-port.git
cd langgraph-decision-port
python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"   # langgraph + pydantic + sqlite saver + pytest + ruff

pytest -q                                    # 153 tests, stub mode, no network
PYTHONPATH=. python scripts/run_stub.py      # per-case outcome table
PYTHONPATH=. python scripts/parity.py        # agreement comparison
```

Everything above runs offline. No API key is used or needed.

## Limitations

- **This is a port of an existing decision flow, not a new agent.** The clinical
  reasoning and policies come from `clinical-ops-copilot`.
- **No held-out evaluation exists here**, for the reason spelled out above. The
  agreement counts are regression tests, not accuracy claims.
- **Demo scope.** 48 synthetic, structurally clean cases across 3 policies. Real
  prior-auth notes are messier, and real extraction is much harder than the regex
  here (that is exactly why the original used an LLM).
- **Stub-mode determinism is not the original agent's behavior.** The original
  extracts with an LLM and is nondeterministic; this port's stub path is a
  deterministic re-implementation of the *decision rule*, not of the extractor.
  The case-045 divergence is the visible cost of that trade.
- **`confidence` is a fixed constant**, not a calibrated probability.
- **No LLM node runs inside this graph.** The exercised LangGraph surface is
  state, conditional routing, `interrupt()`, and checkpointing; it is not
  streaming, subgraphs, `Send` fan-out, or multi-agent supervision.
- **No production concerns** beyond durable checkpointing are addressed: no auth,
  no retry or timeout policy, no observability, no real clinic-ops tool execution
  (the `prepare_*` nodes build a proposed action; nothing is actually sent).
- All patient names are synthetic; the policies are demonstration heuristics, not
  any real payer's criteria.

## Claims boundary

**IS claimable:**
- "LangGraph `StateGraph` port of my own agent's prior-auth decision flow: typed
  state, an action-keyed conditional router, a human-in-the-loop `interrupt()`
  gate, and durable SQLite checkpointing that survives process restart. Demo
  scope, synthetic data."
- "Validated the resume payload and the checkpoint serializer allowlist so the
  graph runs under `LANGGRAPH_STRICT_MSGPACK`."

**NOT claimable:**
- Production LangGraph experience, or LangGraph at scale.
- Any accuracy result. There is no held-out split in this repo.
- That this rule engine outperforms an LLM at prior-auth triage.
- Mastra, OpenAI Agents SDK, or any framework not used here.
- That the deterministic extractor equals the original agent's LLM extraction.
- Any real-EHR, real-payer, or real-patient experience.

## Layout

```
langgraph_port/
  state.py     TypedDict graph state, Pydantic Decision + ReviewDecision schemas
  policy.py    deterministic extractor + policy rule engine
  graph.py     StateGraph: nodes, conditional edges, interrupt(), checkpointers
  data.py      loads bundled synthetic cases, labels, recorded run records
scripts/
  run_stub.py  per-case outcome table -> results/stub_outcomes.json
  parity.py    port vs labels vs original agent -> results/parity.json
tests/         153 tests: topology, stub e2e, interrupt, checkpointing, schema,
               policy, provenance, name hygiene
data/          48 synthetic cases, gold labels, redacted original-run records
```
