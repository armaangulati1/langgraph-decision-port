"""Run every synthetic case through the graph in deterministic stub mode.

Prints a per-case outcome table and writes results/stub_outcomes.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from langgraph_port.data import case_ids, labels
from langgraph_port.graph import decide_case

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    gold = labels()
    rows = []
    correct = 0
    for cid in case_ids():
        out = decide_case(cid)
        exp = gold[cid]["correct_action"]
        ok = out["action"] == exp
        correct += ok
        rows.append({"case_id": cid, "port": out["action"], "label": exp, "match": ok})

    print(f"{'case':<10}{'port':<20}{'label':<20}{'match'}")
    for r in rows:
        print(f"{r['case_id']:<10}{r['port']:<20}{r['label']:<20}{'OK' if r['match'] else 'X'}")
    print(f"\nStub port vs labels: {correct}/{len(rows)}")
    print(
        "Agreement, not accuracy: the rule table was transcribed from the same "
        "synthetic policy text these cases and labels came from (train == test)."
    )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stub_outcomes.json").write_text(
        json.dumps(
            {"total": len(rows), "matching_label": correct, "cases": rows}, indent=2
        )
    )


if __name__ == "__main__":
    main()
