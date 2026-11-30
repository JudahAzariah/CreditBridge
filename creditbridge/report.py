"""The end-to-end product: transcript text in, transfer report out.

    Extract (LLM) -> Filter (rules) -> Retrieve (embeddings) -> Judge (LLM) -> Verify -> Report

Every course lands in exactly one of four buckets:
    match    an equivalent course at the target school, with quoted evidence
    partial  overlaps a target course but would not satisfy it alone
    none     nothing equivalent in the target catalog
    advisor  the system is not sure enough to answer; ask a person
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from . import catalog_ingest, config, index, judge, transcript as transcript_mod
from .schemas import JudgedMatch, Status, Transcript

DISCLAIMER = ("CreditBridge predicts equivalencies from public catalog text. It is not an official "
              "articulation decision. Confirm every result with an advisor or ASSIST.org before you enroll.")
LABELS = {"match": "Likely transfers", "partial": "Partial match", "none": "No equivalent found",
          "advisor": "Ask an advisor"}


class ReportRow(BaseModel):
    code: str
    title: str
    units: Optional[float] = None
    grade: Optional[str] = None
    term: Optional[str] = None
    status: Status
    target_code: Optional[str] = None
    target_title: Optional[str] = None
    target_units: Optional[float] = None
    confidence: float = 0.0
    reasoning: str = ""
    source_evidence: Optional[str] = None
    target_evidence: Optional[str] = None
    advisor_reason: Optional[str] = None
    cached: bool = False
    # Shown on the course-detail screen, so a student can read both descriptions side by side.
    source_description: Optional[str] = None
    target_description: Optional[str] = None
    considered: list[str] = []          # every candidate the judge compared, best first


class TransferReport(BaseModel):
    id: str = ""                    # set when the report is saved
    created: str = ""               # ISO timestamp
    student_name: Optional[str] = None
    source_school: str
    target_school: str
    rows: list[ReportRow]
    seconds: float = 0.0            # wall clock, upload to report
    cost_usd: float = 0.0           # LLM spend for this run (extract + judge)
    llm_calls: int = 0
    cache_hits: int = 0
    model: str = ""

    def count(self, status: Status) -> int:
        return sum(r.status == status for r in self.rows)

    def units(self, status: Status) -> float:
        return sum(r.units or 0 for r in self.rows if r.status == status)

    @property
    def total_units(self) -> float:
        return sum(r.units or 0 for r in self.rows)


def guess_source_school(tr: Transcript, schools: list[str]) -> Optional[str]:
    """Match the school name printed on the transcript to an ingested catalog."""
    name = (tr.school or "").lower()
    return next((s for s in schools if name and (s.lower() in name or name in s.lower())), None)


def _row(course, j: JudgedMatch, source_description: Optional[str] = None) -> ReportRow:
    p = j.predicted
    titles = {c.code: c.title for c in j.candidates}
    return ReportRow(
        source_description=source_description, target_description=p.description if p else None,
        considered=[f"{code} {titles.get(code, '')}".strip() for code in j.ranking] if j.judged else [],
        code=course.code, title=j.source_title or course.title, units=course.units, grade=course.grade,
        term=course.term, status=j.status, target_code=p.code if p else None,
        target_title=p.title if p else None, target_units=p.units if p else None,
        confidence=j.confidence, reasoning=j.reasoning, source_evidence=j.source_evidence,
        target_evidence=j.target_evidence if p else None, advisor_reason=j.advisor_reason, cached=j.cached)


def from_transcript(tr: Transcript, *, source_school: str, target_school: str,
                    embedder_kind: str | None = None, progress=None,
                    extract_cost_usd: float = 0.0, extract_calls: int = 0,
                    started: float | None = None) -> TransferReport:
    """Judge an already-extracted transcript and assemble the report."""
    t0 = started if started is not None else time.perf_counter()
    if target_school not in catalog_ingest.list_schools():
        raise ValueError(f"No catalog for {target_school}. Ingest it first.")
    if not index.is_built(target_school, embedder_kind):
        index.build(target_school, embedder_kind)
    judged = judge.judge_transcript(tr.courses, source_school=source_school, target_school=target_school,
                                    embedder_kind=embedder_kind, progress=progress)
    source_catalog = catalog_ingest.load(source_school)

    def description(code: str) -> Optional[str]:
        found = catalog_ingest.find(source_catalog, code)
        return found.description if found else None

    return TransferReport(
        created=datetime.now().isoformat(timespec="seconds"),
        student_name=tr.student_name, source_school=source_school, target_school=target_school,
        rows=[_row(c, j, description(c.code)) for c, j in zip(tr.courses, judged)],
        seconds=round(time.perf_counter() - t0, 1),
        cost_usd=extract_cost_usd + sum(j.cost_usd for j in judged),
        llm_calls=extract_calls + sum(j.judged and not j.cached for j in judged),
        cache_hits=sum(j.cached for j in judged),
        model="mock" if config.MOCK_LLM else config.MODEL,
    )


def run(text: str, *, target_school: str, source_school: str | None = None,
        embedder_kind: str | None = None, progress=None) -> TransferReport:
    """Transcript text -> report. `source_school` defaults to the school named on the transcript."""
    t0 = time.perf_counter()
    tr, stats = transcript_mod.extract(text)
    src = source_school or guess_source_school(tr, catalog_ingest.list_schools())
    if not src:
        raise ValueError(f"The transcript names '{tr.school or 'no school'}', which has no ingested catalog. "
                         "Choose the source school yourself.")
    return from_transcript(tr, source_school=src, target_school=target_school, embedder_kind=embedder_kind,
                           progress=progress, extract_cost_usd=stats.cost_usd, extract_calls=1, started=t0)


def to_markdown(rep: TransferReport) -> str:
    """A report a student can save or hand to an advisor."""
    out = ["# CreditBridge transfer report", "",
           f"**{rep.source_school} → {rep.target_school}**"
           + (f" · {rep.student_name}" if rep.student_name else ""), "",
           f"> {DISCLAIMER}", "",
           "| | Courses | Units |", "|---|---|---|"]
    for s in ("match", "partial", "none", "advisor"):
        out.append(f"| {LABELS[s]} | {rep.count(s)} | {rep.units(s):g} |")
    out += ["", "| Your course | Units | Result | At " + rep.target_school + " | Confidence |", "|---|---|---|---|---|"]
    for r in rep.rows:
        tgt = f"{r.target_code} {r.target_title}" if r.target_code and r.status != "advisor" else "—"
        conf = f"{r.confidence:.0%}" if r.status != "advisor" or r.confidence else "—"
        units = f"{r.units:g}" if r.units is not None else "?"
        out.append(f"| {r.code} {r.title} | {units} | {LABELS[r.status]} | {tgt} | {conf} |")
    out += ["", "## Why"]
    for r in rep.rows:
        out += ["", f"### {r.code} {r.title}: {LABELS[r.status]}"]
        if r.advisor_reason:
            out.append(f"*Sent to an advisor because:* {r.advisor_reason}")
            if r.target_code:
                out.append(f"*Closest course considered:* {r.target_code} {r.target_title}")
        if r.reasoning and r.reasoning != r.advisor_reason:
            out.append(r.reasoning)
        if r.source_evidence:
            out.append(f'- {r.code}: "{r.source_evidence}"')
        if r.target_evidence and r.target_code:
            out.append(f'- {r.target_code}: "{r.target_evidence}"')
    out += ["", f"_Generated in {rep.seconds:.0f}s · {rep.llm_calls} LLM calls · {rep.cache_hits} cached · "
                f"${rep.cost_usd:.4f} · {rep.model}_", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Saved reports: one JSON file per run in data/reports/
# ---------------------------------------------------------------------------
def save(rep: TransferReport) -> Path:
    if not rep.created:
        rep.created = datetime.now().isoformat(timespec="seconds")
    if not rep.id:
        slug = re.sub(r"[^a-z0-9]+", "-", f"{rep.source_school}-to-{rep.target_school}".lower()).strip("-")
        rep.id = f"{re.sub(r'[^0-9]', '', rep.created)}-{slug}"[:80]
    path = config.REPORT_DIR / f"{rep.id}.json"
    path.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
    return path


def load(report_id: str) -> Optional[TransferReport]:
    if not re.fullmatch(r"[A-Za-z0-9-]+", report_id or ""):      # ids are file names; never accept a path
        return None
    path = config.REPORT_DIR / f"{report_id}.json"
    return TransferReport.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def list_saved() -> list[TransferReport]:
    """Every saved report, newest first. Unreadable files are skipped."""
    out = []
    for path in config.REPORT_DIR.glob("*.json"):
        try:
            out.append(TransferReport.model_validate_json(path.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return sorted(out, key=lambda r: r.created, reverse=True)


def delete(report_id: str) -> bool:
    rep = load(report_id)
    if rep is None:
        return False
    (config.REPORT_DIR / f"{report_id}.json").unlink()
    return True
