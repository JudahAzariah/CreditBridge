"""Generate a SYNTHETIC transcript PDF from real catalog courses (no private student data).

Usage:
    python scripts/make_synthetic_transcript.py --school "Riverside City College" \
        --codes "CIS/CSC-5" "CIS/CSC-17A" "MAT-1A" --out data/transcripts/synthetic_01.pdf
    python scripts/make_synthetic_transcript.py --school "Riverside City College" --random 8
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from creditbridge import catalog_ingest, config
from creditbridge.benchmark import GRADES, TERMS, PlannedCourse, TranscriptPlan

def draw(p: TranscriptPlan, out: Path) -> Path:
    """Print a planned transcript to PDF. Everything printed comes from the plan."""
    c = canvas.Canvas(str(out), pagesize=letter)
    w, h = letter
    y = h - 60
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, f"{p.school.upper()} - UNOFFICIAL TRANSCRIPT")
    y -= 18
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y, "SYNTHETIC TEST DOCUMENT - generated for CreditBridge, not a real student record")
    y -= 26
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Student: {p.student}")
    y -= 14
    c.drawString(50, y, f"Institution: {p.school}")
    y -= 28
    by_term: dict[str, list] = {}
    for course in p.courses:
        by_term.setdefault(course.term, []).append(course)
    total = 0.0
    for term, items in by_term.items():
        c.setFont("Helvetica-Bold", 11)
        c.drawString(50, y, term)
        y -= 16
        c.setFont("Helvetica", 10)
        for course in items:
            total += course.units
            c.drawString(60, y, course.code)
            c.drawString(150, y, course.title[:48])
            c.drawRightString(470, y, f"{course.units:.1f}")
            c.drawString(495, y, course.grade)
            y -= 14
        y -= 10
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y, f"Total units earned: {total:.1f}")
    c.save()
    return out


def make(school: str, courses, out: Path, student: str = "Alex Synthetic", seed: int = 7) -> Path:
    """Transcript of the given catalog courses, three per term, with seeded grades."""
    rng = random.Random(seed)
    p = TranscriptPlan(name=out.stem, student=student, school=school, target_school="", courses=[
        PlannedCourse(code=c.code, title=c.title[:48], units=float(c.units or 3.0), grade=rng.choice(GRADES),
                      term=TERMS[min(i // 3, len(TERMS) - 1)]) for i, c in enumerate(courses)])
    return draw(p, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--school", required=True)
    ap.add_argument("--codes", nargs="*", default=[])
    ap.add_argument("--random", type=int, default=0, help="pick N random courses instead")
    ap.add_argument("--out", type=Path, default=config.TRANSCRIPT_DIR / "synthetic_01.pdf")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    catalog = catalog_ingest.load(args.school)
    if not catalog:
        sys.exit(f"No catalog saved for {args.school}. Ingest it first.")
    if args.random:
        chosen = random.Random(args.seed).sample(catalog, min(args.random, len(catalog)))
    else:
        chosen = [catalog_ingest.find(catalog, code) for code in args.codes]
        missing = [code for code, c in zip(args.codes, chosen) if c is None]
        if missing:
            sys.exit(f"Not in the {args.school} catalog: {missing}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("Wrote", make(args.school, chosen, args.out, seed=args.seed))


if __name__ == "__main__":
    main()
