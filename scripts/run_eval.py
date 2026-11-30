"""Score the embeddings baseline and/or the LLM judge against verified ASSIST pairs.

Usage:
    python scripts/run_eval.py data/ground_truth/rcc_to_ucr.csv \
        --source "Riverside City College" --target "UC Riverside" \
        [--method baseline|judge|both] [--threshold 0.6] [--embedder tfidf] \
        [--split all|tune|report] [--include-unverified]

Tune thresholds on `--split tune` (30%) and report numbers from `--split report` (70%).
`--include-unverified` also scores rows not yet hand-checked; treat that number as provisional.

`--method judge` makes one LLM call per verified row. `--threshold` only affects the baseline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import evaluate, index


def show(rep: evaluate.EvalReport) -> None:
    from creditbridge import config
    mode = f" (sequence mode: {config.SEQUENCE_MODE})" if rep.method == "judge" else ""
    print(f"\n=== {rep.method}{mode} ===")
    print(f"   {'source':<10}{'expected':<20}{'predicted':<12}{'sim':>6}  top-3")
    for p in rep.pairs:
        mark = "OK " if p.hit_top1 else "-- "
        print(f"{mark}{p.source_code:<10}{p.expected:<20}{p.predicted:<12}{p.top1_similarity:>6.2f}  "
              f"{', '.join(p.top_codes[:3])}")
        if rep.method == "judge" and not p.hit_top1:
            print(f"      judge ({p.confidence:.2f}): {p.reasoning}")
    print(f"Top-1 accuracy: {rep.top1_accuracy:.0%} ({rep.n_equivalent} pairs with an equivalent)")
    print(f"Top-3 accuracy: {rep.top3_accuracy:.0%}")
    none_note = f"threshold {rep.threshold}" if rep.method == "baseline" else "judge decision"
    print(f"'No equivalent' detected: {rep.none_detection:.0%} ({rep.n_none} pairs, {none_note})")
    print(f"Overall accuracy: {rep.overall_accuracy:.0%} ({len(rep.pairs)} pairs)")
    print(f"Confidently wrong: {rep.confidently_wrong:.0%} (target < 10%), sent to advisor: {rep.advisor_rate:.0%}")
    if rep.method == "judge":
        print(f"Accuracy on answered courses (not sent to an advisor): {rep.answered_accuracy:.0%}")
        for p in rep.pairs:
            if p.status == "advisor":
                print(f"  advisor: {p.source_code:<10}{'(verdict was right)' if p.hit_top1 else '(verdict was wrong)':<22}"
                      f"{p.advisor_reason[:90]}")
    unverified = sum(not p.verified for p in rep.pairs)
    if unverified:
        print(f"PROVISIONAL: {unverified} of {len(rep.pairs)} rows are not hand-verified.")
    if rep.method == "judge":
        print(f"LLM cost ${rep.cost_usd:.4f}, time {rep.latency_ms / 1000:.1f}s")
    print(f"Not scored: {rep.skipped_unverified} unverified rows, {rep.skipped_no_source} courses not in the "
          f"source catalog, {rep.combo_rows} combo rows (course only counts together with another)")


def show_blocks(rep: evaluate.BlockEvalReport) -> None:
    print("\n=== sequence blocks (from the combination rows) ===")
    for block in rep.blocks:
        items = [i for i in rep.items if i.block == block]
        if not items:
            continue
        print(f"\nBlock: {' + '.join(block)}")
        for i in items:
            mark = "OK " if i.hit else ("ADV" if not i.answered else "-- ")
            exp = "yes" if i.expected else "no"
            got = " or ".join(" + ".join(o) for o in i.predicted_options) or "no"
            print(f"  {mark} {i.target:<9} expected {exp:<4} predicted {got:<28} conf {i.confidence:.2f}")
    for e in rep.errors:
        print(f"  ERROR {e}")
    n = len(rep.items)
    print(f"\nRequirement accuracy: {rep.accuracy:.0%} ({n} block x target checks, {len(rep.blocks)} blocks)")
    print(f"Confidently wrong: {rep.confidently_wrong:.0%}, sent to advisor: {rep.advisor_rate:.0%}, "
          f"LLM cost ${rep.cost_usd:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ground_truth", type=Path)
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--method", default="baseline", choices=["baseline", "judge", "both"])
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--embedder", default=None, choices=[None, "bge", "tfidf"])
    ap.add_argument("--split", default="all", choices=["all", "tune", "report"])
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--sequence-mode", default=None, choices=["off", "advise", "decide"],
                    help="override CREDITBRIDGE_SEQUENCE_MATCHING for this run")
    args = ap.parse_args()
    if args.sequence_mode:
        from creditbridge import config
        config.SEQUENCE_MODE = args.sequence_mode
        config.SEQUENCE_MATCHING = args.sequence_mode in ("advise", "decide")
        config.SEQUENCE_DECIDE = args.sequence_mode == "decide"

    if not index.is_built(args.target, args.embedder):
        index.build(args.target, args.embedder)
    reports = [evaluate.run(args.ground_truth, source_school=args.source, target_school=args.target,
                            threshold=args.threshold, embedder_kind=args.embedder, method=m,
                            include_unverified=args.include_unverified, split=args.split)
               for m in (["baseline", "judge"] if args.method == "both" else [args.method])]
    for rep in reports:
        show(rep)
    if args.method in ("judge", "both"):
        show_blocks(evaluate.run_blocks(args.ground_truth, source_school=args.source, target_school=args.target,
                                        embedder_kind=args.embedder))
    if len(reports) == 2 and reports[0].pairs:
        b, j = reports
        print(f"\n{'':<22}{'baseline':>10}{'judge':>10}")
        for label, attr in [("Top-1 accuracy", "top1_accuracy"), ("Top-3 accuracy", "top3_accuracy"),
                            ("'No equivalent'", "none_detection"), ("Overall", "overall_accuracy"),
                            ("Confidently wrong", "confidently_wrong"), ("Sent to advisor", "advisor_rate")]:
            print(f"{label:<22}{getattr(b, attr):>10.0%}{getattr(j, attr):>10.0%}")


if __name__ == "__main__":
    main()
