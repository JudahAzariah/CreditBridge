"""Does the LLM judge beat the embeddings baseline? Paired comparison over every school pair.

Usage:
    python scripts/compare_matchers.py                 # all verified courses
    python scripts/compare_matchers.py --split report  # tune on 30%, report on the held-out 70%

For each school pair and for all pairs pooled, both matchers are scored on the same courses:
accuracy with Wilson 95% intervals, the judge-minus-baseline difference with a paired bootstrap
95% interval, and an exact McNemar test on the courses where only one matcher is right.
The judge makes one LLM call per course it has not judged before (verdicts are cached).

With --split report, the two free settings are chosen on the 30% tune split first (pooled over
school pairs) and then applied, unchanged, to the held-out 70%:
- baseline: the similarity threshold below which it answers "no equivalent" (best tune accuracy);
- judge: the advisor confidence threshold (the lowest one whose tune confidently-wrong rate is at
  most 10%, the project target).
Changing a threshold only re-routes cached verdicts, so tuning makes no new LLM calls.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import config, evaluate, index

PAIRS = [
    ("rcc_to_ucr.csv", "Riverside City College", "UC Riverside"),
    ("rcc_to_csusb.csv", "Riverside City College", "CSU San Bernardino"),
]


def pct(x: float) -> str:
    return f"{x:.0%}"


def ci(k: int, n: int) -> str:
    low, high = evaluate.wilson(k, n)
    return f"{k / n:.0%} [{low:.0%}, {high:.0%}]" if n else "-"


def show(label: str, b: evaluate.EvalReport, j: evaluate.EvalReport) -> None:
    c = evaluate.compare(b, j)
    adv = sum(p.status == "advisor" for p in j.pairs)
    print(f"\n=== {label}: {c.n} verified courses ===")
    print(f"{'':<26}{'baseline':>22}{'LLM judge':>22}")
    print(f"{'Accuracy (top-1 / NONE)':<26}{ci(c.baseline_correct, c.n):>22}{ci(c.judge_correct, c.n):>22}")
    print(f"{'Top-1, has equivalent':<26}{pct(b.top1_accuracy):>22}{pct(j.top1_accuracy):>22}")
    print(f"{'Top-3, has equivalent':<26}{pct(b.top3_accuracy):>22}{pct(j.top3_accuracy):>22}")
    print(f"{'No equivalent detected':<26}{pct(b.none_detection):>22}{pct(j.none_detection):>22}")
    print(f"{'Confidently wrong':<26}{ci(c.baseline_cw, c.n):>22}{ci(c.judge_cw, c.n):>22}")
    print(f"{'Sent to advisor':<26}{'0%':>22}{pct(adv / c.n if c.n else 0):>22}")
    print(f"Judge - baseline accuracy: {c.diff:+.0%}, 95% CI [{c.diff_low:+.0%}, {c.diff_high:+.0%}]")
    print(f"Courses only the judge got right: {c.only_judge}; only the baseline: {c.only_baseline}; "
          f"exact McNemar p = {c.p_value:.3g}")
    print(f"Confidently wrong: {c.baseline_cw} -> {c.judge_cw}, exact McNemar p = {c.cw_p_value:.3g}")


GRID = [round(0.05 * i, 2) for i in range(0, 20)]


def run_all(method: str, split: str, threshold: float = 0.0) -> list[evaluate.EvalReport]:
    return [evaluate.run(config.GROUND_TRUTH_DIR / g, source_school=s, target_school=t, method=method,
                         split=split, threshold=threshold) for g, s, t in PAIRS]


def tune() -> tuple[float, float]:
    """Choose the baseline threshold and the judge advisor threshold on the tune split."""
    best_t, best_acc = 0.0, -1.0
    for t in GRID:
        acc = evaluate.pool(run_all("baseline", "tune", t)).overall_accuracy
        if acc > best_acc:
            best_t, best_acc = t, acc
    chosen = None
    for a in [x for x in GRID if x >= 0.5]:
        config.ADVISOR_CONFIDENCE = a
        if evaluate.pool(run_all("judge", "tune")).confidently_wrong <= 0.10:
            chosen = a
            break
    chosen = chosen if chosen is not None else GRID[-1]
    print(f"Tuned on the 30% split: baseline threshold {best_t} (tune accuracy {best_acc:.0%}); "
          f"judge advisor threshold {chosen}")
    return best_t, chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "tune", "report"])
    args = ap.parse_args()

    threshold = 0.0
    if args.split == "report":
        threshold, config.ADVISOR_CONFIDENCE = tune()
    base_all, judge_all = [], []
    for csv_name, source, target in PAIRS:
        gt = config.GROUND_TRUTH_DIR / csv_name
        if not index.is_built(target):
            index.build(target)
        b = evaluate.run(gt, source_school=source, target_school=target, method="baseline", split=args.split,
                         threshold=threshold)
        j = evaluate.run(gt, source_school=source, target_school=target, method="judge", split=args.split)
        show(f"{source} -> {target}", b, j)
        print(f"(judge LLM cost this run ${j.cost_usd:.4f}; not scored: {b.skipped_no_source} courses not in "
              f"the source catalog, {b.combo_rows} combination rows)")
        base_all.append(b)
        judge_all.append(j)
    if len(PAIRS) > 1:
        show("All school pairs pooled", evaluate.pool(base_all), evaluate.pool(judge_all))
    print(f"\nSplit: {args.split}. Sequence mode: {config.SEQUENCE_MODE}. Baseline threshold: {threshold}. "
          f"Advisor threshold: {config.ADVISOR_CONFIDENCE}.")


if __name__ == "__main__":
    main()
