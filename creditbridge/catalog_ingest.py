"""Offline step: raw catalog text -> clean, verified CatalogCourse records.

1. Split the raw text into overlapping chunks that fit comfortably in one LLM call.
2. The LLM extracts every course in a chunk as structured JSON.
3. Guardrail: each description must appear WORD FOR WORD in the source text.
   Anything the model paraphrased or invented is flagged verbatim_ok=False,
   because later steps quote these descriptions as evidence.
4. Course level comes from a rule (course numbering), not from the model.
5. Community-college transferability ("UC, CSU" / "CSU" printed under a course) is read from
   the source text by code, not by the model: it decides whether a course can earn credit at
   a UC at all, so it must be exactly what the catalog prints.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from . import config, llm, mock
from .schemas import CatalogCourse, CatalogExtraction, SchoolType, code_keys, infer_level

CHUNK_CHARS = 12_000
OVERLAP_CHARS = 1_500

SYSTEM = """You extract course records from university and college catalog text.
Rules:
- Return every complete course entry that appears in the text, and nothing else.
- Copy `description` EXACTLY as written in the source, character for character. Do not
  summarize, fix typos, reorder, or add words. If a description is cut off at the end of
  the text, skip that course.
- Do not include the prerequisite sentence inside `description`; put it in `prerequisites`.
- `code` is the course code as printed (e.g. "CIS/CSC-5", "CS 010A", "MATH 009A").
- `units` is a number. If a range is printed (e.g. 3-4), use the larger number.
- Never invent a course that is not in the text."""


def normalize(text: str) -> str:
    """Whitespace/typography-insensitive form used for the verbatim check."""
    text = text.replace("­", "")                       # soft hyphen
    text = re.sub(r"-\s*\n\s*", "", text)                    # word broken across lines
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"')
                .replace("–", "-").replace("—", "-"))
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                                  # cut at a paragraph break if we can
            br = text.rfind("\n\n", start + size // 2, end)
            end = br if br != -1 else end
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


@dataclass
class IngestReport:
    school: str
    chunks: int = 0
    extracted: int = 0
    kept: int = 0
    duplicates: int = 0
    filtered_subject: int = 0
    not_verbatim: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    courses: list[CatalogCourse] = field(default_factory=list)


def ingest(
    raw_text: str,
    *,
    school: str,
    school_type: SchoolType,
    catalog_year: Optional[str] = None,
    source: Optional[str] = None,
    subjects: Optional[Iterable[str]] = None,
    progress=None,
) -> IngestReport:
    """Extract, verify and de-duplicate courses from raw catalog text."""
    wanted = {s.strip().upper() for s in subjects} if subjects else None
    report = IngestReport(school=school)
    source_norm = normalize(raw_text)
    by_key: dict[str, CatalogCourse] = {}

    chunks = chunk_text(raw_text)
    report.chunks = len(chunks)
    for i, chunk in enumerate(chunks, 1):
        if progress:
            progress(i, len(chunks))
        result, stats = llm.structured_call(
            operation="catalog_ingest",
            system=SYSTEM,
            user=f"School: {school}\n<source_text>\n{chunk}\n</source_text>",
            output_model=CatalogExtraction,
            tool_name="save_courses",
            tool_description="Save every course record found in the catalog text.",
            mock=mock.catalog,
        )
        report.input_tokens += stats.input_tokens
        report.output_tokens += stats.output_tokens
        report.cost_usd += stats.cost_usd
        report.latency_ms += stats.latency_ms

        for c in result.courses:
            report.extracted += 1
            keys = code_keys(c.code)
            if wanted and not any(re.match(r"[A-Z]+", k).group(0) in wanted for k in keys):
                report.filtered_subject += 1
                continue
            verbatim = normalize(c.description) in source_norm
            course = CatalogCourse(
                school=school, school_type=school_type, code=c.code.strip(), title=c.title.strip(),
                units=c.units, level=infer_level(c.code, school_type), prerequisites=c.prerequisites,
                description=c.description.strip(), catalog_year=catalog_year, source=source,
                verbatim_ok=verbatim,
            )
            key = sorted(keys)[0]
            if key in by_key:                                 # chunk overlap -> keep the better copy
                report.duplicates += 1
                old = by_key[key]
                if (course.verbatim_ok, len(course.description)) > (old.verbatim_ok, len(old.description)):
                    by_key[key] = course
            else:
                by_key[key] = course

    report.courses = list(by_key.values())
    if school_type == "community_college":
        notes = transfer_markers(raw_text, [c.code for c in report.courses])
        for c in report.courses:
            c.transfers_to = notes.get(c.code)
    report.kept = len(report.courses)
    report.not_verbatim = sum(not c.verbatim_ok for c in report.courses)
    return report


# ---------------------------------------------------------------------------
# Storage: one JSON file per school in data/catalogs/
# ---------------------------------------------------------------------------
def slug(school: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", school.lower()).strip("_")


def save(courses: list[CatalogCourse], school: str) -> Path:
    path = config.CATALOG_DIR / f"{slug(school)}.json"
    path.write_text(json.dumps([c.model_dump() for c in courses], indent=2), encoding="utf-8")
    return path


def merge(existing: list[CatalogCourse], new: list[CatalogCourse]) -> tuple[list[CatalogCourse], int]:
    """Append the new courses whose code is not already saved. Existing records are never changed,
    so cached verdicts keyed on their text stay valid. Returns (merged, number added)."""
    have = {k for c in existing for k in code_keys(c.code)}
    added = [c for c in new if not (code_keys(c.code) & have)]
    return existing + added, len(added)


def load(school: str) -> list[CatalogCourse]:
    path = config.CATALOG_DIR / f"{slug(school)}.json"
    if not path.exists():
        return []
    return [CatalogCourse.model_validate(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def list_schools() -> list[str]:
    schools = []
    for p in sorted(config.CATALOG_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if data:
            schools.append(data[0]["school"])
    return schools


def school_type(school: str) -> Optional[str]:
    courses = load(school)
    return courses[0].school_type if courses else None


def source_first(schools: list[str]) -> list[str]:
    """Community colleges first (typical transfer direction), then universities."""
    return sorted(schools, key=lambda s: school_type(s) != "community_college")


def find(courses: list[CatalogCourse], code: str) -> Optional[CatalogCourse]:
    keys = code_keys(code)
    for c in courses:
        if code_keys(c.code) & keys:
            return c
    return None



# ---------------------------------------------------------------------------
# Transferability markers (community colleges)
# ---------------------------------------------------------------------------
_MARKER = re.compile(r"^[ \t]*((?:UC|CSU)(?:[ \t]*,[ \t]*(?:UC|CSU))*)[ \t]*$", re.M)
_CODE_LINE = re.compile(r"^[ \t]*[A-Z]{2,6}(?:/[A-Z]{2,6})?[- ]\d+[A-Z]{0,3}[ \t]*$", re.M)


def transfer_markers(raw_text: str, codes: list[str]) -> dict[str, Optional[list[str]]]:
    """Read the "UC, CSU" / "CSU" line printed under each course.

    Each course's entry runs from the line that starts with its code to the next such line.
    A marker line inside the entry gives its transferability; an entry without one gets []
    (not transferable). If the text has no marker lines at all, the catalog does not print
    transferability, so every course gets None (unknown) rather than "not transferable".
    A code that does not start a line in the text also gets None.
    """
    raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")      # Windows / old Mac line endings
    if not _MARKER.search(raw_text):
        return {c: None for c in codes}
    starts = {}
    for code in codes:
        m = re.search(rf"^[ \t]*{re.escape(code)}(?![0-9A-Za-z])", raw_text, re.M)
        if m:
            starts[code] = m.start()
    # An entry also ends at any line holding only a course code, so a course we did not keep
    # (other subject, filtered out) never lends its marker to the entry before it.
    bounds = sorted(set(starts.values()) | {m.start() for m in _CODE_LINE.finditer(raw_text)})
    order = sorted(starts, key=starts.get)
    out: dict[str, Optional[list[str]]] = {c: None for c in codes}
    for code in order:
        end = next((b for b in bounds if b > starts[code]), len(raw_text))
        found = set()
        for m in _MARKER.finditer(raw_text, starts[code], end):
            found |= {t.strip() for t in m.group(1).split(",")}
        out[code] = sorted(found, key=["UC", "CSU"].index)
    return out


def describe_transfer(transfers_to: Optional[list[str]]) -> str:
    if transfers_to is None:
        return "not printed"
    return ", ".join(transfers_to) if transfers_to else "not transferable"
