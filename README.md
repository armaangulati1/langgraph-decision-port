# langgraph-decision-port

A faithful **LangGraph** re-implementation of a prior-authorization decision
flow, with a **human-in-the-loop approval gate**. The decision logic is ported
from my own `clinical-ops-copilot` agent; here it is expressed as a proper
`StateGraph` with typed state, conditional edges for the three outcomes, and a
`interrupt()` checkpoint where a human signs off before anything acts.

Demo-scope sketch. All data is synthetic and self-authored. The graph runs in a
**fully deterministic stub mode** (no API calls), which is what the tests and CI
exercise.

## What it does, in 60 seconds

A prior-auth request (a clinical note plus a payer policy) enters the graph. The
graph extracts the required fields, checks them against the policy, and routes to
one of three outcomes:

- **submit** — every required field present and every threshold met.
- **request-more-info** — a required field is missing or unverifiable, so it
  drafts a note back to the provider instead of guessing.
- **deny-risk** — all fields present but a policy threshold is not met.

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
               | decide |            package a validated Decision; set routing
               +--------+
                    |
        conditional fan-out on action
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

## How the human-in-the-loop gate works

`human_approval` calls LangGraph's `interrupt()` with the proposed decision and
action. That **suspends the graph** and surfaces the payload to the caller. The
graph is compiled with a checkpointer (`MemorySaver`), so the paused state is
durable against a `thread_id`. A human resumes it with:

```python
from langgraph.types import Command
graph.invoke(Command(resume={"approved": True, "reviewer": "dr-a"}), config)
```

On resume, the node records `final_status = "executed"` (approved) or
`"held_for_review"` (rejected). Nothing downstream runs before that resume — the
approval is a real gate, not a log line. See `tests/test_interrupt.py`.

## Honesty architecture: stub mode vs live

- **Stub mode (default, tested, CI):** `policy_check` extracts fields with a
  deterministic regex extractor and `decide` applies a fixed rule table
  (`langgraph_port/policy.py`). No model, no key, no network. The `confidence`
  field is a fixed constant (1.0), not a model probability, and is labeled as
  such.
- **No live LLM extraction node is claimed or run here.** The original agent's
  LLM extraction stays in the original repo. This port's contribution is the
  graph structure and the deterministic decision path, so live parity is done by
  comparison, below, not by re-running an LLM inside this repo.

## Results

### Stub-mode outcomes vs the locked labels (`results/stub_outcomes.json`)

The synthetic set is 48 cases across three payer policies (rheumatoid arthritis /
Humira, type-2 diabetes / Ozempic, chronic migraine / Aimovig), each with a
human/LLM-authored gold label.

| comparison | agreement |
|---|---|
| **Port vs gold labels** | **47 / 48 (97.9%)** |

The one divergence is **case-045**, and it is the honest illustration of the
stub-vs-LLM boundary. Its note reads *"episodic migraine without chronic migraine
features."* The LLM labeler treated that as a *documented-but-wrong* diagnosis
(present, fails the chronic requirement -> **deny-risk**). The deterministic
regex extractor cannot make that semantic call: it sees no confirmed chronic
diagnosis and routes to **request-more-info**. A regex reads presence; an LLM
reads meaning. The test suite asserts this divergence explicitly rather than
papering over it (`tests/test_stub_e2e.py`).

### Live parity vs the original agent (`results/parity.json`)

Parity is measured against the original agent's **first-party recorded
decisions**, committed from its `data/runs/eval/{locked_test,dev}` logs. Using
recorded outputs makes this **$0 and fully reproducible**; no fresh model calls
were made.

| comparison | agreement |
|---|---|
| Port vs original agent (parity) | 44 / 48 (91.7%) |
| Port vs gold labels | 47 / 48 (97.9%) |
| Original agent vs gold labels (baseline) | 45 / 48 (93.8%) |

The port and the original LLM agent disagree on 4 cases. On **3 of those 4**
(case-009, case-039, case-042) the deterministic port matches the gold label and
the original LLM agent did not; on the 4th (case-045) the port is the one that
diverges. So the two systems agree 44/48, and where they differ it is mostly the
deterministic path being closer to the label. This is expected: a rule engine is
more consistent on clean structured notes, while an LLM handles semantic edges
(episodic-vs-chronic) that a regex misses.

Reproduce:

```bash
pip install langgraph pydantic
PYTHONPATH=. python scripts/run_stub.py     # stub outcomes table
PYTHONPATH=. python scripts/parity.py        # parity comparison
pytest -q                                    # 71 tests, stub mode
```

## Limitations

- **This is a port of an existing decision flow, not a new agent.** The clinical
  reasoning and policies come from `clinical-ops-copilot`.
- **Demo scope.** 48 synthetic, structurally clean cases across 3 policies. Real
  prior-auth notes are messier, and real extraction is much harder than the regex
  here (that is exactly why the original used an LLM).
- **Stub-mode determinism is not the original agent's behavior.** The original
  extracts with an LLM and is nondeterministic; this port's stub path is a
  deterministic re-implementation of the *decision rule*, not of the extractor.
  The case-045 divergence is the visible cost of that trade.
- **`confidence` is a fixed constant**, not a calibrated probability.
- **No production concerns** are addressed: no persistence beyond an in-memory
  checkpointer, no auth, no real clinic-ops tool execution (the `prepare_*` nodes
  build a proposed action; nothing is actually sent).
- All patient names are synthetic; the policies are demonstration heuristics, not
  any real payer's criteria.

## Claims boundary

**IS claimable:**
- "LangGraph `StateGraph` port of my own agent's prior-auth decision flow: typed
  state, conditional edges for three outcomes, and a human-in-the-loop
  `interrupt()` gate. Demo scope, synthetic data."
- "Deterministic stub mode reproduces 47/48 of the locked labels and agrees with
  the original agent on 44/48; the divergences are documented (regex vs semantic
  extraction)."

**NOT claimable:**
- Production LangGraph experience, or LangGraph at scale.
- Mastra, OpenAI Agents SDK, or any framework not used here.
- That the deterministic extractor equals the original agent's LLM extraction.
- Any real-EHR, real-payer, or real-patient experience.

## Layout

```
langgraph_port/
  state.py     TypedDict graph state + Pydantic Decision schema
  policy.py    deterministic extractor + policy rule engine
  graph.py     StateGraph: nodes, conditional edges, interrupt() gate
  data.py      loads bundled synthetic cases, labels, recorded parity decisions
scripts/
  run_stub.py  per-case outcome table -> results/stub_outcomes.json
  parity.py    port vs labels vs original agent -> results/parity.json
tests/         71 tests: topology, stub e2e, interrupt, schema, policy, name-guard
data/          48 synthetic cases, labels, original agent recorded decisions
```
