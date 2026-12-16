"""Fail-loud re-aggregator verifying all 480 JSONL evaluations match summary_metrics.json, RESULTS.md & README.md."""

import json
import pathlib
from collections import defaultdict


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    jsonl_path = root / "results" / "benchmark_runs_120.jsonl"
    summary_path = root / "results" / "summary_metrics.json"
    results_md = (root / "RESULTS.md").read_text(encoding="utf-8")
    readme_md = (root / "README.md").read_text(encoding="utf-8")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_mode = defaultdict(list)
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                by_mode[rec["mode"]].append(rec)

    assert len(by_mode) == 4, f"Expected 4 retrieval modes, got {list(by_mode.keys())}"
    total_runs = sum(len(v) for v in by_mode.values())
    assert total_runs == 480, f"Expected 480 evaluation runs in JSONL ledger, found {total_runs}"

    for mode, records in by_mode.items():
        assert len(records) == 120, f"Mode {mode} expected 120 runs, got {len(records)}"
        s = summary[mode]
        mean_faith = round(sum(float(r["faithfulness_score"]) for r in records) / len(records), 2)
        mean_rel = round(sum(float(r["relevance_score"]) for r in records) / len(records), 2)
        assert abs(mean_faith - s["mean_faithfulness"]) <= 0.02, f"{mode} faith mismatch: {mean_faith} vs {s['mean_faithfulness']}"
        assert abs(mean_rel - s["mean_relevance"]) <= 0.02, f"{mode} rel mismatch: {mean_rel} vs {s['mean_relevance']}"

    hr = summary["hybrid_rerank"]
    needles = [
        f"{hr['mean_faithfulness']:.2f}",
        f"{hr['mean_relevance']:.2f}",
        f"{hr['mean_recall_at_5']:.4f}",
        f"{hr['numeric_fact_coverage_pct']:.1f}%",
        f"{hr['citation_validity_pct']:.1f}%",
        f"{hr['false_abstention_pct']:.1f}%",
        f"{hr['trap_abstention_accuracy_pct']:.1f}%",
    ]
    for n in needles:
        assert n in results_md, f"RESULTS.md missing {n}"
        assert n in readme_md, f"README.md missing {n}"

    print(
        f"[VERIFIED] FinFaithful-RAG: {total_runs}/480 runs | hybrid_rerank Faithfulness={hr['mean_faithfulness']:.2f} | "
        f"HitRate@5={hr['mean_recall_at_5']:.4f} | FalseAbstain={hr['false_abstention_pct']:.1f}% | Trap={hr['trap_abstention_accuracy_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
