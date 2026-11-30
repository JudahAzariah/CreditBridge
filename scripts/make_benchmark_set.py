"""Generate the synthetic benchmark transcripts and their answer key.

Usage:
    python scripts/make_benchmark_set.py            # 20 transcripts in data/transcripts/bench/

Each transcript draws 4-8 courses at random (seeded, so the set is reproducible) from the RCC
catalog; about a third also include one general-education course that is not in the catalog.
Targets alternate between UC Riverside and CSU San Bernardino. manifest.json records exactly
what each PDF prints, so the benchmark can score the LLM's transcript extraction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import catalog_ingest, config
from creditbridge.benchmark import plan
from make_synthetic_transcript import draw

SOURCE = "Riverside City College"
TARGETS = ["UC Riverside", "CSU San Bernardino"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, default=config.TRANSCRIPT_DIR / "bench")
    args = ap.parse_args()

    catalog = catalog_ingest.load(SOURCE)
    if not catalog:
        sys.exit(f"No catalog saved for {SOURCE}. Ingest it first.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plans = []
    for i in range(1, args.count + 1):
        p = plan(f"bench_{i:02d}", catalog, school=SOURCE, target_school=TARGETS[(i - 1) % len(TARGETS)],
                 seed=1000 + i)
        draw(p, args.out_dir / f"{p.name}.pdf")
        plans.append(p.to_dict())
    (args.out_dir / "manifest.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    n = sum(len(p["courses"]) for p in plans)
    outside = sum(not c["in_catalog"] for p in plans for c in p["courses"])
    print(f"Wrote {len(plans)} transcripts ({n} courses, {outside} outside the catalog) to {args.out_dir}")


if __name__ == "__main__":
    main()
