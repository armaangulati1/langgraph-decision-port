"""Live-parity comparison: LangGraph port vs the original agent's decisions.

Uses the original agent's first-party recorded decisions (committed from its
data/runs/eval logs), so this comparison costs $0 and is fully reproducible.
Writes results/parity.json.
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
    print(f"Port vs labels (ground truth):      {port_vs_label}/{n}")
    print(f"Port vs original agent (parity):    {port_vs_orig}/{n}")
    print(f"Original agent vs labels (baseline):{orig_vs_label}/{n}")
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
