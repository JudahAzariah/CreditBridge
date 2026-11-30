"""End-to-end benchmark helpers: synthetic transcript plans and extraction scoring.

A synthetic transcript is planned first (which courses, units, grades and terms are printed),
then drawn as a PDF from that plan, so the plan is an exact answer key for what the LLM should
read back. The benchmark script (scripts/benchmark.py) runs the whole pipeline on each PDF and
compares the extracted transcript with its plan.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Optional

from .schemas import CatalogCourse, Transcript, code_keys

GRADES = ["A", "A", "A-", "B+", "B", "B", "B-", "C+", "C"]
TERMS = ["Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026"]

# Common general-education courses that are NOT in the CS/Math catalog, to exercise the
# "not in the source catalog" path. Codes and titles follow RCC's style but are not checked
# against RCC's catalog; they are labelled as outside the catalog in the plan.
OUTSIDE_CATALOG = [("ENG-1A", "English Composition", 4.0), ("HIST-6", "Political and Social History of the U.S.", 3.0),
                   ("PSY-1", "General Psychology", 3.0), ("COM-1", "Public Speaking", 3.0),
                   ("PHY-4A", "Mechanics", 4.0), ("ART-1", "Art History", 3.0)]


@dataclass
class PlannedCourse:
    code: str
    title: str
    units: float
    grade: str
    term: str
    in_catalog: bool = True


@dataclass
class TranscriptPlan:
    name: str                     # file stem, e.g. "bench_01"
    student: str
    school: str
    target_school: str
    courses: list[PlannedCourse] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TranscriptPlan":
        return cls(**{**d, "courses": [PlannedCourse(**c) for c in d["courses"]]})


def plan(name: str, catalog: list[CatalogCourse], *, school: str, target_school: str, seed: int,
         n_courses: tuple[int, int] = (4, 8), outside_share: float = 0.35) -> TranscriptPlan:
    """A reproducible transcript: 4-8 catalog courses, sometimes one course outside the catalog."""
    rng = random.Random(seed)
    k = rng.randint(*n_courses)
    picked = rng.sample(catalog, min(k, len(catalog)))
    rows = [(c.code, c.title, c.units or 3.0, True) for c in picked]
    if rng.random() < outside_share:
        code, title, units = rng.choice(OUTSIDE_CATALOG)
        rows.insert(rng.randrange(len(rows) + 1), (code, title, units, False))
    courses = [PlannedCourse(code=code, title=title[:48], units=float(units), grade=rng.choice(GRADES),
                             term=TERMS[min(i // 3, len(TERMS) - 1)], in_catalog=inside)
               for i, (code, title, units, inside) in enumerate(rows)]
    return TranscriptPlan(name=name, student=f"Synthetic Student {name[-2:]}", school=school,
                          target_school=target_school, courses=courses)


@dataclass
class ExtractionScore:
    expected: int                 # courses printed on the transcript
    extracted: int                # courses the LLM returned
    matched: int                  # extracted courses whose code matches a printed one
    units_ok: int                 # matched courses with the right units
    grade_ok: int
    term_ok: int
    school_ok: bool               # the printed institution was read back
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.matched / self.expected if self.expected else 1.0

    @property
    def precision(self) -> float:
        return self.matched / self.extracted if self.extracted else 1.0


def _same(a: str, b: str) -> bool:
    return bool(code_keys(a) & code_keys(b))


def score_extraction(p: TranscriptPlan, tr: Transcript) -> ExtractionScore:
    """Compare the extracted transcript with the plan it was printed from."""
    used: set[int] = set()
    matched = units_ok = grade_ok = term_ok = 0
    extra = []
    for c in tr.courses:
        i = next((i for i, e in enumerate(p.courses) if i not in used and _same(c.code, e.code)), None)
        if i is None:
            extra.append(c.code)
            continue
        used.add(i)
        e = p.courses[i]
        matched += 1
        units_ok += c.units is not None and abs(c.units - e.units) < 1e-6
        grade_ok += (c.grade or "").upper() == e.grade.upper()
        term_ok += (c.term or "").strip().lower() == e.term.lower()
    return ExtractionScore(
        expected=len(p.courses), extracted=len(tr.courses), matched=matched, units_ok=units_ok,
        grade_ok=grade_ok, term_ok=term_ok,
        school_ok=bool(tr.school) and p.school.lower() in (tr.school or "").lower(),
        missing=[e.code for i, e in enumerate(p.courses) if i not in used], extra=extra)


def percentile(values: list[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return None
    import math
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))     # rank = ceil(q% of n)
    return s[k]
