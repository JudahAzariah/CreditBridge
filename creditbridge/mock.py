"""Regex stand-ins for the LLM, used ONLY when CREDITBRIDGE_MOCK_LLM=1 (tests, offline dev).

They understand the simple fixture formats in tests/fixtures. Real catalogs and
transcripts are messy; that is what the LLM is for.
"""
from __future__ import annotations

import re

from .schemas import (BlockRequirement, BlockVerdict, CatalogExtraction, ExtractedCatalogCourse, JudgeVerdict,
                      Transcript, TranscriptCourse)

_SOURCE = re.compile(r"<source_text>\n?(.*?)</source_text>", re.S)


def _body(prompt: str) -> str:
    m = _SOURCE.search(prompt)
    return m.group(1) if m else prompt


# Fixture catalog block:
#   CODE - Title (4 units)
#   Prerequisite: ...        (optional)
#   Description text...
_HEADER = re.compile(r"^([A-Z]{2,6}(?:/[A-Z]{2,6})?[- ]\d+[A-Z]?) - (.+?) \((\d+(?:\.\d+)?) units?\)\s*$", re.M)


def catalog(prompt: str) -> CatalogExtraction:
    text = _body(prompt)
    heads = list(_HEADER.finditer(text))
    courses = []
    for i, h in enumerate(heads):
        block = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)].strip()
        prereq = None
        lines = block.splitlines()
        if lines and lines[0].lower().startswith("prerequisite"):
            prereq = lines[0].split(":", 1)[1].strip()
            lines = lines[1:]
        desc = " ".join(l.strip() for l in lines if l.strip())
        if len(desc) >= 10:
            courses.append(ExtractedCatalogCourse(code=h.group(1), title=h.group(2).strip(),
                                                  units=float(h.group(3)), prerequisites=prereq, description=desc))
    return CatalogExtraction(courses=courses)


# PyMuPDF prints each transcript cell on its own line:  CODE / Title / units / grade
_CODE = re.compile(r"^[A-Z]{2,6}(?:/[A-Z]{2,6})?[- ]\d+[A-Z]?$")
_TERM = re.compile(r"^(Fall|Spring|Summer|Winter) \d{4}$")
_GRADE = re.compile(r"^([A-F][+-]?|P|NP|CR|NC|W|IP)$")


def transcript(prompt: str) -> Transcript:
    lines = [l.strip() for l in _body(prompt).splitlines() if l.strip()]
    name = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Student:")), None)
    school = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Institution:")), None)
    rows, term, i = [], None, 0
    while i < len(lines):
        if _TERM.match(lines[i]):
            term = lines[i]
        elif _CODE.match(lines[i]) and i + 3 < len(lines) and _GRADE.match(lines[i + 3]):
            rows.append(TranscriptCourse(code=lines[i], title=lines[i + 1], units=float(lines[i + 2]),
                                         grade=lines[i + 3], term=term))
            i += 3
        i += 1
    return Transcript(student_name=name, school=school, courses=rows)


# Judge prompt: one <source code="..."> block and several <candidate code="..."> blocks,
# each with "title:" and "description:" lines. The stand-in picks the candidate whose words
# overlap the source most, and says "no equivalent" when even the best overlap is small.
_BLOCK = re.compile(r'<(source|candidate|target) code="([^"]+)">\n(.*?)</\1>', re.S)
_STOP = set("a an and the of to in for with on or is are as by its into introduction topics include "
            "including course students".split())
JUDGE_MIN_OVERLAP = 0.12


def _words(block: str) -> set[str]:
    text = " ".join(l.split(":", 1)[1] for l in block.splitlines()
                    if l.startswith(("title:", "description:")))
    return {w for w in re.findall(r"[a-z+#]+", text.lower()) if w not in _STOP and len(w) > 1}


def _description(block: str) -> str:
    return next((l.split(":", 1)[1].strip() for l in block.splitlines() if l.startswith("description:")), "")


def judge(prompt: str) -> JudgeVerdict:
    blocks = _BLOCK.findall(prompt)
    source = next(b for kind, _, b in blocks if kind == "source")
    sw = _words(source)
    scored = sorted(((len(sw & _words(b)) / max(1, len(sw | _words(b))), code, b)
                     for kind, code, b in blocks if kind == "candidate"), reverse=True)
    best, code, block = scored[0] if scored else (0.0, None, "")
    hit = best >= JUDGE_MIN_OVERLAP
    return JudgeVerdict(
        match_type="equivalent" if hit else "none",
        equivalent_code=code if hit else None,
        ranking=[c for _, c, _ in scored],
        confidence=round(min(1.0, 0.6 + best), 2),
        reasoning=f"Mock judge: best word overlap {best:.2f} with {code}.",
        source_evidence=" ".join(_description(source).split()[:6]) or None,
        target_evidence=(" ".join(_description(block).split()[:6]) or None) if hit else None,
    )



def block(prompt: str) -> BlockVerdict:
    """Sequence stand-in: each target is satisfied by the single source course that overlaps it most."""
    blocks = _BLOCK.findall(prompt)
    sources = [(code, _words(b)) for kind, code, b in blocks if kind == "source"]
    reqs = []
    for kind, code, b in blocks:
        if kind != "target":
            continue
        tw = _words(b)
        best, src = max(((len(tw & sw) / max(1, len(tw | sw)), s) for s, sw in sources), default=(0.0, None))
        hit = best >= JUDGE_MIN_OVERLAP
        reqs.append(BlockRequirement(
            target_code=code, options=[[src]] if hit else [], confidence=round(min(1.0, 0.6 + best), 2),
            reasoning=f"Mock block judge: best word overlap {best:.2f} with {src}.",
            target_evidence=(" ".join(_description(b).split()[:6]) or None) if hit else None))
    return BlockVerdict(requirements=reqs)
