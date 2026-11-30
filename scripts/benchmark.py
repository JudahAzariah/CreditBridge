"""End-to-end benchmark: upload -> report, on the synthetic transcript set.

Usage:
    python scripts/make_benchmark_set.py      # once: 20 transcripts + manifest.json
    python scripts/benchmark.py               # cold run, then warm run

Every transcript goes through the full pipeline (LLM extraction, rules, retrieval, LLM judge,
verification, sequence handling, report). The run uses its own verdict cache, so the project's
cache is never read or changed:
  cold = the benchmark cache starts empty (every judge call goes to the LLM)
  warm = the same transcripts again, now with the cache filled by the cold run
Extraction is not cached, so the warm run still makes one LLM call per transcript.

Writes data/benchmarks/benchmark_results.json and benchmark_results.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import config, report
from creditbridge.benchmark import TranscriptPlan, percentile, score_extraction
from creditbridge.llm import LLMError
from creditbridge.pdf_text import read_text
from creditbridge.schemas import Transcript, TranscriptCourse

TARGET_SECONDS = 60


def run_once(plans: list[TranscriptPlan], folder: Path, label: str) -> list[dict]:
    out = []
    for p in plans:
        text = read_text(folder / f"{p.name}.pdf")
        t0 = time.perf_counter()
        try:
            rep = report.run(text, target_school=p.target_school)
        except (LLMError, ValueError) as e:
            out.append({"name": p.name, "error": str(e)[:300], "seconds": round(time.perf_counter() - t0, 1)})
            print(f"  {label} {p.name}: ERROR {e}")
            continue
        tr = Transcript(student_name=rep.student_name, school=rep.source_school, courses=[
            TranscriptCourse(code=r.code, title=r.title, units=r.units, grade=r.grade, term=r.term)
            for r in rep.rows])
        sc = score_extraction(p, tr)
        row = {"name": p.name, "target": p.target_school, "courses": len(p.courses),
               "seconds": rep.seconds, "cost_usd": round(rep.cost_usd, 5), "llm_calls": rep.llm_calls,
               "cache_hits": rep.cache_hits, "statuses": dict(collections.Counter(r.status for r in rep.rows)),
               "outside_catalog_to_advisor": sum(r.status == "advisor" for r in rep.rows
                                                 if not any(c.code == r.code and c.in_catalog for c in p.courses)),
               "extraction": {**sc.__dict__, "recall": sc.recall, "precision": sc.precision}}
        out.append(row)
        print(f"  {label} {p.name}: {rep.seconds:5.1f}s  ${rep.cost_usd:.4f}  {rep.llm_calls} LLM calls, "
              f"{rep.cache_hits} cached  extraction {sc.matched}/{sc.expected}")
    return out


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    secs = [r["seconds"] for r in ok]
    ex = [r["extraction"] for r in ok]
    statuses = collections.Counter()
    for r in ok:
        statuses.update(r["statuses"])
    return {
        "transcripts": len(rows), "errors": len(rows) - len(ok), "courses": sum(r["courses"] for r in ok),
        "seconds_p50": percentile(secs, 50), "seconds_p90": percentile(secs, 90),
        "seconds_max": max(secs) if secs else None,
        "under_target": sum(s < TARGET_SECONDS for s in secs),
        "cost_total": round(sum(r["cost_usd"] for r in ok), 4),
        "cost_per_transcript": round(sum(r["cost_usd"] for r in ok) / len(ok), 4) if ok else None,
        "llm_calls": sum(r["llm_calls"] for r in ok), "cache_hits": sum(r["cache_hits"] for r in ok),
        "extraction_recall": sum(e["matched"] for e in ex) / max(1, sum(e["expected"] for e in ex)),
        "extraction_precision": sum(e["matched"] for e in ex) / max(1, sum(e["extracted"] for e in ex)),
        "units_accuracy": sum(e["units_ok"] for e in ex) / max(1, sum(e["matched"] for e in ex)),
        "grade_accuracy": sum(e["grade_ok"] for e in ex) / max(1, sum(e["matched"] for e in ex)),
        "term_accuracy": sum(e["term_ok"] for e in ex) / max(1, sum(e["matched"] for e in ex)),
        "school_detected": sum(e["school_ok"] for e in ex),
        "statuses": dict(statuses),
    }


def markdown(cold: dict, warm: dict, rows_cold: list[dict], rows_warm: list[dict], date: str) -> str:
    def money(x):
        return f"${x:.4f}" if x is not None else "-"

    def pct(x):
        return f"{x:.1%}"
    lines = [f"# CreditBridge end-to-end benchmark ({date})", "",
             f"{cold['transcripts']} synthetic RCC transcripts ({cold['courses']} courses), targets alternating "
             f"UC Riverside and CSU San Bernardino. Model `{config.MODEL}`, {config.JUDGE_WORKERS} parallel judge "
             f"calls, sequence mode `{config.SEQUENCE_MODE}`. Cold = empty verdict cache; warm = same transcripts "
             "again with the cache from the cold run.", "",
             "| | Cold | Warm |", "|---|---|---|",
             f"| Upload to report, median | {cold['seconds_p50']}s | {warm['seconds_p50']}s |",
             f"| 90th percentile | {cold['seconds_p90']}s | {warm['seconds_p90']}s |",
             f"| Slowest | {cold['seconds_max']}s | {warm['seconds_max']}s |",
             f"| Under {TARGET_SECONDS}s | {cold['under_target']}/{cold['transcripts']} | "
             f"{warm['under_target']}/{warm['transcripts']} |",
             f"| Cost per transcript | {money(cold['cost_per_transcript'])} | {money(warm['cost_per_transcript'])} |",
             f"| Total cost | {money(cold['cost_total'])} | {money(warm['cost_total'])} |",
             f"| LLM calls / cache hits | {cold['llm_calls']} / {cold['cache_hits']} | "
             f"{warm['llm_calls']} / {warm['cache_hits']} |",
             f"| Errors | {cold['errors']} | {warm['errors']} |", "",
             "**Transcript extraction** (LLM output vs. what each PDF prints, cold run):", "",
             f"- Courses found: {pct(cold['extraction_recall'])} recall, {pct(cold['extraction_precision'])} precision",
             f"- Of the courses found: units {pct(cold['units_accuracy'])}, grade {pct(cold['grade_accuracy'])}, "
             f"term {pct(cold['term_accuracy'])} exactly right",
             f"- Source school detected from the transcript: {cold['school_detected']}/{cold['transcripts']}", "",
             "**Report outcomes** (cold run, all courses): "
             + ", ".join(f"{k} {v}" for k, v in sorted(cold["statuses"].items())), "",
             "| Transcript | Target | Courses | Cold s | Warm s | Cold $ | Warm $ | Extraction |",
             "|---|---|---|---|---|---|---|---|"]
    warm_by = {r["name"]: r for r in rows_warm}
    for r in rows_cold:
        w = warm_by.get(r["name"], {})
        if "error" in r:
            lines.append(f"| {r['name']} | | | {r['seconds']} | | error | | {r['error'][:60]} |")
            continue
        e = r["extraction"]
        lines.append(f"| {r['name']} | {r['target']} | {r['courses']} | {r['seconds']} | {w.get('seconds', '-')} | "
                     f"{r['cost_usd']:.4f} | {w.get('cost_usd', 0):.4f} | {e['matched']}/{e['expected']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=config.TRANSCRIPT_DIR / "bench")
    ap.add_argument("--out-dir", type=Path, default=config.DATA_DIR / "benchmarks")
    args = ap.parse_args()

    plans = [TranscriptPlan.from_dict(d)
             for d in json.loads((args.folder / "manifest.json").read_text(encoding="utf-8"))]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config.CACHE_DB = args.out_dir / "benchmark_cache.sqlite"       # isolated from the project cache
    if config.CACHE_DB.exists():
        config.CACHE_DB.unlink()
    config.CACHE = True

    print(f"Cold run ({len(plans)} transcripts, empty cache)")
    rows_cold = run_once(plans, args.folder, "cold")
    print("Warm run (same transcripts, cache from the cold run)")
    rows_warm = run_once(plans, args.folder, "warm")
    cold, warm = summarize(rows_cold), summarize(rows_warm)
    date = time.strftime("%Y-%m-%d")
    (args.out_dir / "benchmark_results.json").write_text(json.dumps(
        {"date": date, "model": config.MODEL, "cold": cold, "warm": warm,
         "rows_cold": rows_cold, "rows_warm": rows_warm}, indent=2), encoding="utf-8")
    md = markdown(cold, warm, rows_cold, rows_warm, date)
    (args.out_dir / "benchmark_results.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
