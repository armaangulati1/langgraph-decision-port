"""Agreement comparison: LangGraph port vs the original agent's recorded decisions.

Reads the recorded decisions from data/provenance/original_agent_runs.redacted.jsonl,
so this comparison makes no model calls, costs $0, and is reproducible from the
committed evidence. See data/provenance/README.md for what that file contains.

Read the output alongside the caveat in the README: the port's rule table was
transcribed from the same synthetic policy text the cases and labels were built
from, so there is no held-out split and these are agreement counts, not accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

from langgraph_port.data import case_ids, labels, original_agent_decisions
from langgraph_port.graph import decide_case

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    gold = labels()
    recorded = original_agent_decisions()
    rows = []
    port_vs_label = port_vs_orig = orig_vs_label = 0
    for cid in case_ids():
        port = decide_case(cid)["action"]
        lab = gold[cid]["correct_action"]
        orig = recorded[cid]["action"]
        port_vs_label += port == lab
        port_vs_orig += port == orig
        orig_vs_label += orig == lab
        rows.append(
            {"case_id": cid, "port": port, "original_agent": orig, "label": lab}
        )

    n = len(rows)
    print("Agreement counts over all 48 cases. NOT accuracy: no held-out split.")
    print(f"Port vs labels (train == test):     {port_vs_label}/{n}")
    print(f"Port vs original agent:             {port_vs_orig}/{n}")
    print(f"Original agent vs labels:           {orig_vs_label}/{n}")
    print("\nDisagreements (port vs original agent):")
    for r in rows:
        if r["port"] != r["original_agent"]:
            print(
                f"  {r['case_id']}: port={r['port']:<18} original={r['original_agent']:<18} label={r['label']}"
            )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "parity.json").write_text(
        json.dumps(
            {
                "n": n,
                "caveat": (
                    "Agreement counts, not accuracy. The port's rule table was "
                    "transcribed from the same synthetic payer-policy text the "
                    "cases and labels were generated from, so train == test."
                ),
                "port_vs_label": port_vs_label,
                "port_vs_original_agent": port_vs_orig,
                "original_agent_vs_label": orig_vs_label,
                "cases": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
