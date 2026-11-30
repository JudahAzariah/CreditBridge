"""Pipeline step 2 (Filter): cheap unit and level rules that run before any LLM call.

"Same topic" is not "same credit". Two filter rules remove candidates that could never be the
answer, however similar their descriptions read:

- Level: a lower-division course cannot stand in for an upper-division or graduate course.
- Units: a course cannot stand in, on its own, for one worth far more credit. Quarter
  units are converted to semester units first (1 quarter unit = 2/3 semester unit).
- Transferability: a community-college course earns UC credit only if its own catalog marks
  it UC-transferable ("UC, CSU"), and CSU credit only if marked CSU-transferable. Applies only
  when the catalog prints these markers (transfers_to is not None).

Rules only ever remove candidates. They never pick a match.

`in_sequence` is not a filter: the judge uses it to decide when a verdict needs an advisor.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from . import config
from .schemas import CatalogCourse, code_keys

QUARTER_TO_SEMESTER = 2 / 3


def semester_units(units: Optional[float], school: str) -> Optional[float]:
    if units is None:
        return None
    quarter = school.strip().lower() in config.QUARTER_SCHOOLS
    return round(units * QUARTER_TO_SEMESTER, 2) if quarter else float(units)


def level_ok(source: CatalogCourse, candidate: CatalogCourse) -> bool:
    if "unknown" in (source.level, candidate.level):
        return True
    return source.level == candidate.level


def units_ok(source: CatalogCourse, candidate: CatalogCourse) -> bool:
    s, c = semester_units(source.units, source.school), semester_units(candidate.units, candidate.school)
    if not s or not c:
        return True                                   # unknown units: let the judge decide
    return s >= config.MIN_UNIT_RATIO * c


def allowed(source: Optional[CatalogCourse], candidate: CatalogCourse) -> bool:
    """True if `candidate` may be offered as an equivalent for `source`."""
    if source is None or not config.APPLY_RULES:
        return True
    return level_ok(source, candidate) and units_ok(source, candidate) and transfer_ok(source, candidate)


_SYSTEM_MARK = {"uc": "UC", "csu": "CSU"}


def transfer_ok(source: CatalogCourse, candidate: CatalogCourse) -> bool:
    return transfer_block(source, candidate.school_type) is None


def transfer_block(source: Optional[CatalogCourse], target_type: Optional[str]) -> Optional[str]:
    """Why `source` can never earn credit at a `target_type` school, or None if it can (or we can't tell)."""
    if (source is None or not config.TRANSFER_RULE or source.school_type != "community_college"
            or source.transfers_to is None):
        return None
    mark = _SYSTEM_MARK.get(target_type or "")
    if mark is None or mark in source.transfers_to:
        return None
    listed = (f"transferable to {', '.join(source.transfers_to)} only" if source.transfers_to
              else "not transferable")
    return (f"{source.school}'s catalog lists {source.code} as {listed}. Only courses it marks "
            f"{mark}-transferable can earn credit at a {mark} campus.")


_SEQ_KEY = re.compile(r"^([A-Z]+)(\d+)([A-Z]+)$")


def _seq_parts(code: str) -> set[tuple[str, str, str]]:
    return {m.groups() for k in code_keys(code) if (m := _SEQ_KEY.match(k))}


def in_sequence(code: str, catalog_codes: Iterable[str]) -> bool:
    """True if `code` has a lettered sibling in the same catalog: CSC-17A next to CSC-17B, or
    CS 010A next to CS 010C. A plain number next to a lettered one (CS 161 and the lab CS 161L)
    does not count, and neither does a lone lettered course (CSC-14A with no CSC-14B)."""
    mine = _seq_parts(code)
    if not mine:
        return False
    for other in catalog_codes:
        for subj, num, suffix in _seq_parts(other):
            if any(subj == s and num == n and suffix != x for s, n, x in mine):
                return True
    return False



def family_keys(code: str) -> set[tuple[str, str]]:
    """(subject, number) of a lettered code: CS 010B -> {("CS", "10")}. Empty for unlettered codes."""
    return {(s, n) for s, n, _ in _seq_parts(code)}


def family(code: str, catalog: list[CatalogCourse]) -> list[CatalogCourse]:
    """Every lettered course in `catalog` that shares `code`'s subject and number, in code order."""
    keys = family_keys(code)
    return sorted((c for c in catalog if family_keys(c.code) & keys), key=lambda c: sorted(code_keys(c.code)))
