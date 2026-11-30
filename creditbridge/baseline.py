"""The embeddings-only baseline matcher.

For each transcript course: look up its full description in the SOURCE school's catalog,
embed it, and return the top-k most similar courses in the TARGET school's catalog that
pass the unit and level rules (rules.py).
The baseline's prediction is simply the top-1 candidate. The LLM judge (Week 2) must beat it.
"""
from __future__ import annotations

from . import catalog_ingest, config, index, rules
from .schemas import Candidate, MatchResult, TranscriptCourse


def match_course(code: str, title: str, *, source_school: str, target_school: str,
                 k: int = config.TOP_K, embedder_kind: str | None = None,
                 source_catalog=None) -> MatchResult:
    source_catalog = source_catalog if source_catalog is not None else catalog_ingest.load(source_school)
    src = catalog_ingest.find(source_catalog, code)
    query = src.embed_text() if src else title          # fall back to the title alone
    # Over-fetch, then keep the first k that pass the rules, so filtering does not shrink the shortlist.
    hits = index.search(target_school, query, k=k * 6 if config.APPLY_RULES and src else k,
                        embedder_kind=embedder_kind)
    hits = [(c, s) for c, s in hits if rules.allowed(src, c)][:k]
    return MatchResult(
        source_code=code,
        source_title=src.title if src else title,
        source_found_in_catalog=src is not None,
        candidates=[Candidate(code=c.code, title=c.title, units=c.units, level=c.level,
                              similarity=s, description=c.description) for c, s in hits],
    )


def match_transcript(courses: list[TranscriptCourse], *, source_school: str, target_school: str,
                     k: int = config.TOP_K, embedder_kind: str | None = None) -> list[MatchResult]:
    source_catalog = catalog_ingest.load(source_school)
    return [match_course(c.code, c.title, source_school=source_school, target_school=target_school,
                         k=k, embedder_kind=embedder_kind, source_catalog=source_catalog)
            for c in courses]
