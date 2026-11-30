"""Pydantic models: the shapes every LLM output must match before the app trusts it."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

SchoolType = Literal["community_college", "uc", "csu", "private"]
Level = Literal["lower", "upper", "graduate", "unknown"]
MatchType = Literal["equivalent", "partial", "none"]
Status = Literal["match", "partial", "none", "advisor"]


# ---------------------------------------------------------------------------
# Course codes: "CIS/CSC-5", "CSC 5", "CS 010A" and "cs10a" must all line up.
# ---------------------------------------------------------------------------
_CODE_RE = re.compile(r"^\s*([A-Za-z]{1,6}(?:\s*/\s*[A-Za-z]{1,6})*)\s*[- ]?\s*0*(\d+)([A-Za-z]{0,3})\s*$")


def code_keys(code: str) -> set[str]:
    """Return every normalized key a course code answers to.

    "CIS/CSC-5" -> {"CIS5", "CSC5"};  "CS 010A" -> {"CS10A"}.
    Leading zeros are dropped so "CS 010A" and "CS 10A" match.
    """
    m = _CODE_RE.match(code or "")
    if not m:
        return {re.sub(r"[^A-Z0-9]", "", (code or "").upper())}
    subjects = [s.strip().upper() for s in m.group(1).split("/")]
    number, suffix = m.group(2), m.group(3).upper()
    return {f"{s}{number}{suffix}" for s in subjects}


def course_number(code: str) -> Optional[int]:
    m = re.search(r"(\d+)", code or "")
    return int(m.group(1)) if m else None


def infer_level(code: str, school_type: SchoolType) -> Level:
    """Rule-based course level. Community colleges are all lower division."""
    if school_type == "community_college":
        return "lower"
    n = course_number(code)
    if n is None:
        return "unknown"
    if school_type == "csu" and n >= 1000:          # CSU four-digit numbering
        return "lower" if n < 3000 else "upper" if n < 5000 else "graduate"
    return "lower" if n < 100 else "upper" if n < 200 else "graduate"


# ---------------------------------------------------------------------------
# Catalog courses (offline ingestion)
# ---------------------------------------------------------------------------
class ExtractedCatalogCourse(BaseModel):
    """What the LLM returns for one course found in raw catalog text."""
    code: str = Field(min_length=2, max_length=40)
    title: str = Field(min_length=2, max_length=200)
    units: Optional[float] = Field(default=None, ge=0, le=20)
    prerequisites: Optional[str] = None
    description: str = Field(min_length=10)


class CatalogExtraction(BaseModel):
    courses: list[ExtractedCatalogCourse]


class CatalogCourse(BaseModel):
    """One stored course record: the unit of retrieval."""
    school: str
    school_type: SchoolType
    code: str
    title: str
    units: Optional[float] = None
    level: Level = "unknown"
    prerequisites: Optional[str] = None
    description: str
    catalog_year: Optional[str] = None
    source: Optional[str] = None
    verbatim_ok: bool = True   # description found word-for-word in the source text
    # Community colleges print where a course transfers ("UC, CSU", "CSU"). ["UC", "CSU"] / ["CSU"],
    # [] = the catalog prints these markers but none for this course, None = unknown.
    transfers_to: Optional[list[str]] = None

    @property
    def doc_id(self) -> str:
        return f"{self.school}::{sorted(code_keys(self.code))[0]}"

    def embed_text(self) -> str:
        return f"{self.title}. {self.description}"


# ---------------------------------------------------------------------------
# Transcripts (online, per student)
# ---------------------------------------------------------------------------
class TranscriptCourse(BaseModel):
    code: str = Field(min_length=2, max_length=40)
    title: str = Field(min_length=2, max_length=200)
    units: Optional[float] = Field(default=None, ge=0, le=20)
    grade: Optional[str] = Field(default=None, max_length=5)
    term: Optional[str] = None

    @field_validator("grade")
    @classmethod
    def grade_format(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip().upper()
        allowed = {"A", "A+", "A-", "B", "B+", "B-", "C", "C+", "C-", "D", "D+", "D-",
                   "F", "P", "NP", "CR", "NC", "W", "I", "IP"}
        if v not in allowed:
            raise ValueError(f"unrecognized grade '{v}'")
        return v


class Transcript(BaseModel):
    student_name: Optional[str] = None
    school: Optional[str] = None
    courses: list[TranscriptCourse]


# ---------------------------------------------------------------------------
# Matching + evaluation
# ---------------------------------------------------------------------------
class Candidate(BaseModel):
    code: str
    title: str
    units: Optional[float]
    level: Level
    similarity: float
    description: str


class MatchResult(BaseModel):
    source_code: str
    source_title: str
    source_found_in_catalog: bool
    candidates: list[Candidate]

    @property
    def top1(self) -> Optional[Candidate]:
        return self.candidates[0] if self.candidates else None


# ---------------------------------------------------------------------------
# LLM judge (Week 2)
# ---------------------------------------------------------------------------
class JudgeVerdict(BaseModel):
    """What the LLM returns after comparing one source course with its candidates."""
    match_type: MatchType = Field(
        description="equivalent = one candidate covers substantially the same content at the same level. "
                    "partial = the closest candidate overlaps but the source covers only part of it, "
                    "or would need a second course to satisfy it. none = no candidate is close.")
    equivalent_code: Optional[str] = Field(
        default=None,
        description="Code of the ONE matched candidate (equivalent or partial), copied exactly from "
                    "the list. null when match_type is none.")
    ranking: list[str] = Field(
        default_factory=list,
        description="Candidate codes, most likely equivalent first. Only codes from the list.")
    confidence: float = Field(ge=0, le=1, description="0 = guess, 1 = certain.")
    reasoning: str = Field(min_length=10, max_length=1200,
                           description="2-4 sentences: topics shared, topics missing, units, level.")
    source_evidence: Optional[str] = Field(
        default=None, description="Short phrase copied word for word from the source description.")
    target_evidence: Optional[str] = Field(
        default=None, description="Short phrase copied word for word from the chosen candidate's "
                                  "description. null if no candidate is equivalent.")


class JudgedMatch(BaseModel):
    """A judge verdict after the code-side guardrails have been applied."""
    source_code: str
    source_title: str
    source_found_in_catalog: bool
    candidates: list[Candidate]                 # retrieval order (the baseline's ranking)
    match_type: MatchType = "none"
    status: Status = "advisor"                  # what the report shows; "advisor" = needs human review
    advisor_reason: Optional[str] = None        # why this was routed to an advisor
    predicted_code: Optional[str] = None        # matched candidate (equivalent or partial), else None
    ranking: list[str] = Field(default_factory=list)   # judge's order, completed with retrieval order
    confidence: float = 0.0
    reasoning: str = ""
    source_evidence: Optional[str] = None
    target_evidence: Optional[str] = None
    evidence_ok: bool = True                    # every quoted phrase appears in the description it cites
    judged: bool = True                         # False = the LLM was not called (nothing to compare)
    sequence: bool = False                      # flagged by the sequence rule (sequence -> sequence)
    block: Optional[str] = None                 # the block verdict this result came from, if any
    cached: bool = False                        # verdict reused from the pair cache (no LLM call)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0

    @property
    def predicted(self) -> Optional[Candidate]:
        return next((c for c in self.candidates if c.code == self.predicted_code), None)



# ---------------------------------------------------------------------------
# Sequence-level matching
# ---------------------------------------------------------------------------
class BlockRequirement(BaseModel):
    """How one target course is satisfied by a block of related source courses."""
    target_code: str = Field(description="One target course, copied exactly from the target list.")
    options: list[list[str]] = Field(
        default_factory=list,
        description="Each option is a set of source course codes from the block that TOGETHER satisfy the "
                    "target course. Several options = any one of them is enough. [] = not satisfied.")
    confidence: float = Field(ge=0, le=1, description="0 = guess, 1 = certain.")
    reasoning: str = Field(min_length=10, max_length=800, description="1-3 sentences.")
    target_evidence: Optional[str] = Field(
        default=None, description="Short phrase copied word for word from the target course's description. "
                                  "null when the target is not satisfied.")


class BlockVerdict(BaseModel):
    requirements: list[BlockRequirement] = Field(description="Exactly one entry per target course.")
