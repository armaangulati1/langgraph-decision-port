# Provenance: `original_agent_runs.redacted.jsonl`

This file is the evidence behind every "original agent" number in the top-level
README. It holds one record per case for the 48 cases in `data/cases/`, taken
from the run logs of the original `clinical-ops-copilot` agent.

## Where it came from, and why it is copied here

The original agent wrote per-case run logs to `data/runs/eval/{split}/agent_runs.jsonl`.
**That directory is gitignored in the original repository**, so it is not
browsable there and never has been. Rather than cite a path a reader cannot
open, the fields needed to check the comparison are committed here.

Run: **2026-06-23**, model **`claude-sonnet-4-5`**, 48 records, zero errors,
`$0.85` total estimated cost. Two splits: `locked_test` (16 cases) and `dev`
(32 cases). The split names are the original repository's; this port treats all
48 as one set and does not use the split for anything except recording where a
case came from.

## What was kept and what was dropped

Kept, per record:

| field | meaning |
|---|---|
| `case_id` | joins to `data/cases/<case_id>.json` |
| `split`, `source_file` | which original log the record came from |
| `run_started_at`, `run_completed_at` | wall-clock bounds of that run |
| `model`, `planner_latency_ms` | which model produced the decision, and how long it took |
| `input_tokens`, `output_tokens`, `estimated_cost_usd` | usage as the original recorded it |
| `tool_calls` | the tool names the agent called, in order |
| `error` | `null` on all 48 |
| `decision_action` | the recorded action, and the only field the parity script consumes |
| `decision_confidence`, `decision_rationale` | the model's own confidence and reasoning text |

Dropped: the full tool-call result payloads (extraction dictionaries, field
confidences, evidence spans, policy documents) and per-call argument summaries.
They are large, and none of them are needed to check the comparison. The
original log already stored patient names as `[NAME]`; the case notes in
`data/cases/` are synthetic and self-authored, so nothing here is real patient
data.

The full rationale text is kept deliberately. It is what makes the recorded
decisions auditable rather than a bare column of labels: a reader can see the
model's stated reasoning on each of the four cases where it disagrees with this
port, instead of taking the disagreement on trust.

## Checking it

`tests/test_provenance.py` asserts the shape of this file (48 records, one
record per case, a single model, no errors, disjoint splits, actions inside the
three-outcome vocabulary) and that the parity comparison reads its actions from
here rather than from a hand-maintained summary.
