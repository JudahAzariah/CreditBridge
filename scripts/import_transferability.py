"""Add UC/CSU transferability to an already-ingested community-college catalog.

Reads the "UC, CSU" / "CSU" line printed under each course in the raw catalog text and stores
it on the saved course records. No LLM call, and descriptions are left untouched, so the vector
index and cached judge verdicts stay valid. New ingests do this automatically.

Usage:
    python scripts/import_transferability.py data/raw/rcc_cis_mat.txt --school "Riverside City College"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from creditbridge import catalog_ingest
from creditbridge.pdf_text import read_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--school", required=True)
    args = ap.parse_args()

    courses = catalog_ingest.load(args.school)
    if not courses:
        sys.exit(f"No saved catalog for {args.school}. Ingest it first.")
    if courses[0].school_type != "community_college":
        sys.exit(f"{args.school} is not a community college; transferability markers do not apply.")
    notes = catalog_ingest.transfer_markers(read_text(args.file), [c.code for c in courses])
    for c in courses:
        c.transfers_to = notes.get(c.code)
        print(f"{c.code:<10} {catalog_ingest.describe_transfer(c.transfers_to)}")
    path = catalog_ingest.save(courses, args.school)
    found = sum(c.transfers_to is not None for c in courses)
    print(f"\nSaved {path}: {found} of {len(courses)} courses located in the text; "
          f"{sum(bool(c.transfers_to) and 'UC' in c.transfers_to for c in courses)} UC-transferable.")


if __name__ == "__main__":
    main()
