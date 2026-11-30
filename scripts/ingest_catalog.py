"""Ingest a catalog file (PDF or text copied from the catalog website) with the LLM.

Usage:
    python scripts/ingest_catalog.py data/raw/ucr_cs.txt --school "UC Riverside" \
        --type uc --year 2025-2026 --subjects CS MATH
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import catalog_ingest, index
from creditbridge.pdf_text import read_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--school", required=True)
    ap.add_argument("--type", required=True, choices=["community_college", "uc", "csu", "private"])
    ap.add_argument("--year", default=None)
    ap.add_argument("--subjects", nargs="*", default=None, help="e.g. CS MATH (default: keep all)")
    ap.add_argument("--no-index", action="store_true", help="skip building the vector index")
    ap.add_argument("--merge", action="store_true",
                    help="add the new courses to the saved catalog instead of replacing it")
    args = ap.parse_args()

    text = read_text(args.file)
    rep = catalog_ingest.ingest(
        text, school=args.school, school_type=args.type, catalog_year=args.year,
        source=args.file.name, subjects=args.subjects,
        progress=lambda i, n: print(f"  chunk {i}/{n} ..."),
    )
    courses = rep.courses
    if args.merge:
        courses, added = catalog_ingest.merge(catalog_ingest.load(args.school), rep.courses)
        print(f"\nMerged: {added} new courses added, {rep.kept - added} already in the catalog (kept as they were)")
    path = catalog_ingest.save(courses, args.school)
    print(f"\n{args.school}: {len(courses)} courses saved to {path}")
    print(f"  extracted {rep.extracted}, duplicates {rep.duplicates}, other subjects {rep.filtered_subject}")
    print(f"  NOT verbatim (flagged): {rep.not_verbatim}")
    print(f"  tokens in/out {rep.input_tokens}/{rep.output_tokens}, cost ${rep.cost_usd:.4f}, "
          f"time {rep.latency_ms / 1000:.1f}s")
    if not args.no_index:
        print(f"  indexed {index.build(args.school)} courses")


if __name__ == "__main__":
    main()
