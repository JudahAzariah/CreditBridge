"""Score a matcher against official articulation agreements (ASSIST.org).

Two matchers share one scoring path so their numbers are comparable:
    method="baseline"  top-1 embedding neighbour (optionally "NONE" below a similarity threshold)
    method="judge"     the LLM judge's pick among the same top-k candidates, or "NONE"

Ground-truth CSV columns (extra columns such as provenance are ignored here):
    source_code, target_code, verified, relation, combo_with, note
`target_code` = NONE means ASSIST lists no equivalent. Only rows with verified=yes are scored.

Rows are grouped by source course, because ASSIST often accepts more than one answer:
- several `single` rows for one source (cross-listed courses, or one course covering two)
  mean any of those targets is correct;
- `relation=combo` rows (the course only counts together with another) are not single-course
  equivalences, so they are recorded but not scored;
- a source course that is not in the ingested source catalog cannot be matched on its
  description, so it is skipped and counted, not scored as a miss.

Per-course scoring asks "what does this course alone earn?". A course the sequence rule flags
is resolved as a one-course block against its whole target sequence (sequence.py).

`run_blocks` scores the combination rows: blocks of courses are built from the ground truth
(each combination, the combination minus each member, and the lettered series its members
belong to), and every target course of the block's sequences is scored as satisfied or not.
Expected = some ASSIST option for that target is a subset of the block. A target course that
appears in no row was listed by ASSIST as "No Course Articulated" (both department agreements
cover every course in our UCR catalog), so its expected answer is "not satisfied".
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import baseline, catalog_ingest, config, judge, rules, sequence
from .schemas import code_keys


@dataclass
class PairResult:
    source_code: str
    expected: str                 # target code or "NONE"
    predicted: str                # top-1 code, or "NONE" if below the threshold
    top_codes: list[str]
    top1_similarity: float
    hit_top1: bool
    hit_top3: bool
    source_found: bool
    confidence: float = 0.0       # judge only
    reasoning: str = ""           # judge only
    evidence_ok: bool = True      # judge only
    status: str = "match"         # judge only: match / partial / none / advisor
    advisor_reason: str = ""      # judge only: why the verdict went to an advisor
    block: str = ""               # judge only: block verdict, when resolved as a sequence
    verified: bool = True         # False = row not yet hand-checked against ASSIST


@dataclass
class EvalReport:
    pairs: list[PairResult] = field(default_factory=list)
    skipped_unverified: int = 0
    skipped_no_source: int = 0    # source course not in the ingested catalog
    skipped_combo: int = 0        # source courses that only appear in combo rows
    combo_rows: int = 0           # combo rows recorded in the file (never scored)
    threshold: float = 0.0
    method: str = "baseline"
    cost_usd: float = 0.0
    latency_ms: int = 0

    def _subset(self, has_equivalent: bool) -> list[PairResult]:
        return [p for p in self.pairs if (p.expected != "NONE") == has_equivalent]

    @property
    def top1_accuracy(self) -> float:
        s = self._subset(True)
        return sum(p.hit_top1 for p in s) / len(s) if s else 0.0

    @property
    def top3_accuracy(self) -> float:
        s = self._subset(True)
        return sum(p.hit_top3 for p in s) / len(s) if s else 0.0

    @property
    def none_detection(self) -> float:
        s = self._subset(False)
        return sum(p.predicted == "NONE" for p in s) / len(s) if s else 0.0

    @property
    def overall_accuracy(self) -> float:
        """Share of all scored pairs answered correctly, "no equivalent" rows included."""
        return sum(p.hit_top1 for p in self.pairs) / len(self.pairs) if self.pairs else 0.0

    @property
    def confidently_wrong(self) -> float:
        """Share of all pairs where the system gave a wrong answer WITHOUT sending it to an advisor.
        The baseline never abstains, so for it this is simply the error rate."""
        if not self.pairs:
            return 0.0
        return sum(not p.hit_top1 and p.status != "advisor" for p in self.pairs) / len(self.pairs)

    @property
    def answered_accuracy(self) -> float:
        """Accuracy on the pairs the system answered itself (not sent to an advisor)."""
        answered = [p for p in self.pairs if p.status != "advisor"]
        return sum(p.hit_top1 for p in answered) / len(answered) if answered else 0.0

    @property
    def advisor_rate(self) -> float:
        return sum(p.status == "advisor" for p in self.pairs) / len(self.pairs) if self.pairs else 0.0

    @property
    def n_equivalent(self) -> int:
        return len(self._subset(True))

    @property
    def n_none(self) -> int:
        return len(self._subset(False))


TUNE_SHARE = 0.30


def split_of(source_code: str, target_code: str = "") -> str:
    """Stable 30/70 split by source course, so every row for a course lands in the same half."""
    key = sorted(code_keys(source_code))[0]
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    return "tune" if (h % 100) < TUNE_SHARE * 100 else "report"


def assign_splits(source_codes) -> dict[str, str]:
    """Exactly TUNE_SHARE of the distinct source courses go to "tune", the rest to "report".

    Courses are ordered by the same stable hash split_of uses, and the first 30% are the tune
    set, so the split has the declared size even for a small file. Adding courses to a file can
    move a few courses between the halves.
    """
    keys = sorted({sorted(code_keys(c))[0] for c in source_codes},
                  key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    n_tune = round(TUNE_SHARE * len(keys))
    return {k: ("tune" if i < n_tune else "report") for i, k in enumerate(keys)}


def load_ground_truth(path: Path, *, include_unverified: bool = False,
                      split: str = "all") -> tuple[list[dict], int]:
    """Rows to score and the number skipped as unverified. `split` is all / tune / report."""
    if split not in {"all", "tune", "report"}:
        raise ValueError(f"unknown split '{split}'")
    kept, skipped = [], 0
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if not (r.get("source_code") or "").strip() or not (r.get("target_code") or "").strip():
                continue
            r["_verified"] = (r.get("verified") or "").strip().lower() in {"yes", "y", "true", "1"}
            if not r["_verified"] and not include_unverified:
                skipped += 1
            else:
                kept.append(r)
    if split == "all":
        return kept, skipped
    halves = assign_splits(r["source_code"] for r in kept)
    return [r for r in kept if halves[sorted(code_keys(r["source_code"]))[0]] == split], skipped


def _same(a: str, b: str) -> bool:
    return bool(code_keys(a) & code_keys(b))


def _is_combo(row: dict) -> bool:
    return (row.get("relation") or "").strip().lower() == "combo"


def run(ground_truth: Path, *, source_school: str, target_school: str,
        threshold: float = 0.0, embedder_kind: str | None = None, method: str = "baseline",
        include_unverified: bool = False, split: str = "all", progress=None) -> EvalReport:
    if method not in {"baseline", "judge"}:
        raise ValueError(f"unknown method '{method}'")
    rows, skipped = load_ground_truth(ground_truth, include_unverified=include_unverified, split=split)
    report = EvalReport(skipped_unverified=skipped, threshold=threshold, method=method)
    source_catalog = catalog_ingest.load(source_school)

    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(sorted(code_keys(r["source_code"]))[0], []).append(r)
    report.combo_rows = sum(_is_combo(r) for r in rows)

    for i, group in enumerate(groups.values(), 1):
        if progress:
            progress(i, len(groups))
        source_code = group[0]["source_code"].strip()
        singles = [r for r in group if not _is_combo(r)]
        if not singles:
            report.skipped_combo += 1
            continue
        source = catalog_ingest.find(source_catalog, source_code)
        if source is None:
            report.skipped_no_source += 1
            continue
        targets = list(dict.fromkeys(r["target_code"].strip().upper() for r in singles))
        is_none = targets == ["NONE"]
        accepted = [t for t in targets if t != "NONE"]

        m = baseline.match_course(source_code, source_code, source_school=source_school,
                                  target_school=target_school, k=5, embedder_kind=embedder_kind,
                                  source_catalog=source_catalog)
        codes = [c.code for c in m.candidates]
        sim = m.candidates[0].similarity if m.candidates else 0.0
        extra = {}
        if method == "judge":
            j = judge.judge_match(m, source=source, target_school=target_school)
            if j.sequence and config.SEQUENCE_MATCHING:      # this course alone, against its whole sequence
                sequence.resolve([j], source_school=source_school, target_school=target_school)
            # Only a full "equivalent" counts as predicting a course; "partial" predicts no equivalent.
            predicted = j.predicted_code if j.match_type == "equivalent" and j.predicted_code else "NONE"
            codes = j.ranking
            extra = dict(confidence=j.confidence, reasoning=j.reasoning, evidence_ok=j.evidence_ok,
                         status=j.status, advisor_reason=j.advisor_reason or "", block=j.block or "")
            report.cost_usd += j.cost_usd
            report.latency_ms += j.latency_ms
        else:
            predicted = codes[0] if codes and sim >= threshold else "NONE"

        def ok(code: str) -> bool:
            return any(_same(code, t) for t in accepted)

        report.pairs.append(PairResult(
            source_code=source_code, expected="NONE" if is_none else " / ".join(accepted),
            predicted=predicted, top_codes=codes[:5], top1_similarity=sim,
            hit_top1=(predicted == "NONE") if is_none else (predicted != "NONE" and ok(predicted)),
            hit_top3=False if is_none else any(ok(c) for c in codes[:3]),
            source_found=True, verified=all(r["_verified"] for r in singles), **extra,
        ))
    return report



# ---------------------------------------------------------------------------
# Block-level evaluation (combination rows)
# ---------------------------------------------------------------------------
@dataclass
class RequirementResult:
    block: tuple[str, ...]
    target: str
    expected: bool                # ASSIST: some option for `target` is inside the block
    predicted: bool               # the block judge said the block satisfies `target`
    predicted_options: list[list[str]]
    expected_options: list[list[str]]
    confidence: float
    answered: bool                # False = would go to an advisor (low confidence or bad quote)
    reasoning: str = ""

    @property
    def hit(self) -> bool:
        return self.expected == self.predicted


@dataclass
class BlockEvalReport:
    items: list[RequirementResult] = field(default_factory=list)
    blocks: list[tuple[str, ...]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cost_usd: float = 0.0

    @property
    def accuracy(self) -> float:
        return sum(i.hit for i in self.items) / len(self.items) if self.items else 0.0

    @property
    def confidently_wrong(self) -> float:
        return sum(not i.hit and i.answered for i in self.items) / len(self.items) if self.items else 0.0

    @property
    def advisor_rate(self) -> float:
        return sum(not i.answered for i in self.items) / len(self.items) if self.items else 0.0


def _key(code: str) -> str:
    return sorted(code_keys(code))[0]


def ground_truth_options(rows: list[dict]) -> dict[str, list[frozenset[str]]]:
    """Target key -> the source sets that satisfy it (single rows and combination rows)."""
    out: dict[str, list[frozenset[str]]] = {}
    for r in rows:
        target = r["target_code"].strip()
        if target.upper() == "NONE":
            continue
        alts = [a.strip() for a in (r.get("combo_with") or "").split(" or ") if a.strip()] if _is_combo(r) else [""]
        for alt in alts:
            option = frozenset(_key(c) for c in [r["source_code"], alt] if c)
            if option not in out.setdefault(_key(target), []):
                out[_key(target)].append(option)
    return out


def evaluation_blocks(rows: list[dict], source_catalog) -> list[tuple[str, ...]]:
    """Blocks derived from the combination rows only (never from predictions)."""
    blocks: list[tuple[str, ...]] = []

    def add(codes) -> None:
        exact = sorted({catalog_ingest.find(source_catalog, c).code for c in codes})
        if exact and tuple(exact) not in blocks:
            blocks.append(tuple(exact))

    series = []
    for r in rows:
        if not _is_combo(r):
            continue
        for alt in [a.strip() for a in (r.get("combo_with") or "").split(" or ") if a.strip()]:
            option = [r["source_code"].strip(), alt]
            if not all(catalog_ingest.find(source_catalog, c) for c in option):
                continue
            add(option)
            for c in option:
                add([o for o in option if o != c])
                fam = rules.family(catalog_ingest.find(source_catalog, c).code, source_catalog)
                if len(fam) > 1 and [f.code for f in fam] not in series:
                    series.append([f.code for f in fam])
    for s in series:
        add(s)
    if len(series) > 1:
        add([c for s in series for c in s])
    return blocks


def run_blocks(ground_truth: Path, *, source_school: str, target_school: str,
               embedder_kind: str | None = None, progress=None) -> BlockEvalReport:
    rows, _ = load_ground_truth(ground_truth)
    options = ground_truth_options(rows)
    source_catalog, target_catalog = catalog_ingest.load(source_school), catalog_ingest.load(target_school)
    report = BlockEvalReport(blocks=evaluation_blocks(rows, source_catalog))
    for i, codes in enumerate(report.blocks, 1):
        if progress:
            progress(i, len(report.blocks))
        sources = [catalog_ingest.find(source_catalog, c) for c in codes]
        families: set = set()
        for s in sources:                     # same target families production would use for these courses
            m = baseline.match_course(s.code, s.title, source_school=source_school, target_school=target_school,
                                      embedder_kind=embedder_kind, source_catalog=source_catalog)
            families |= sequence.families_of(judge.judge_match(m, source=s, target_school=target_school),
                                             target_catalog)
        families |= sequence.block_search_families(sources, target_school, target_catalog, embedder_kind)
        if not families:
            continue
        block = sequence.Block(source_courses=sources,
                               target_courses=sequence.family_courses(families, target_catalog))
        res = sequence.judge_block(block, source_school=source_school, target_school=target_school)
        report.cost_usd += res.cost_usd
        if res.verdict is None:
            report.errors.append(f"{' + '.join(codes)}: {res.error}")
            continue
        have = {_key(c) for c in codes}
        for r in res.verdict.requirements:
            target = next(c for c in block.target_courses if c.code == r.target_code)
            expected = [sorted(o) for o in options.get(_key(r.target_code), [])]
            report.items.append(RequirementResult(
                block=codes, target=r.target_code,
                expected=any(set(o) <= have for o in expected), predicted=bool(r.options),
                predicted_options=r.options, expected_options=expected, confidence=r.confidence,
                answered=r.confidence >= config.ADVISOR_CONFIDENCE and
                         (not r.options or judge._quoted(r.target_evidence, target.description)),
                reasoning=r.reasoning))
    return report


# ---------------------------------------------------------------------------
# Baseline vs. judge: paired significance test and confidence intervals
# ---------------------------------------------------------------------------
@dataclass
class Comparison:
    """Baseline and judge scored on the same courses."""
    n: int
    baseline_correct: int
    judge_correct: int
    only_baseline: int            # baseline right, judge wrong
    only_judge: int               # judge right, baseline wrong
    p_value: float                # exact McNemar test, two-sided
    diff: float                   # judge accuracy - baseline accuracy
    diff_low: float               # bootstrap 95% interval for diff
    diff_high: float
    baseline_cw: int              # confidently wrong (the baseline never abstains)
    judge_cw: int
    cw_p_value: float             # exact McNemar on "confidently wrong"

    @property
    def baseline_accuracy(self) -> float:
        return self.baseline_correct / self.n if self.n else 0.0

    @property
    def judge_accuracy(self) -> float:
        return self.judge_correct / self.n if self.n else 0.0


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_diff(a: list[int], b: list[int], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Paired bootstrap 95% interval for mean(b) - mean(a), resampling courses."""
    import random
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]


def compare(baseline: EvalReport, judge_rep: EvalReport) -> Comparison:
    """Pair the two reports course by course (courses missing from either are dropped)."""
    jb = {p.source_code: p for p in judge_rep.pairs}
    paired = [(p, jb[p.source_code]) for p in baseline.pairs if p.source_code in jb]
    a = [int(b.hit_top1) for b, _ in paired]
    c = [int(j.hit_top1) for _, j in paired]
    cw_b = [int(not b.hit_top1) for b, _ in paired]
    cw_j = [int(not j.hit_top1 and j.status != "advisor") for _, j in paired]
    low, high = bootstrap_diff(a, c)
    n = len(paired)
    return Comparison(
        n=n, baseline_correct=sum(a), judge_correct=sum(c),
        only_baseline=sum(x and not y for x, y in zip(a, c)), only_judge=sum(y and not x for x, y in zip(a, c)),
        p_value=mcnemar_exact(sum(x and not y for x, y in zip(a, c)), sum(y and not x for x, y in zip(a, c))),
        diff=(sum(c) - sum(a)) / n if n else 0.0, diff_low=low, diff_high=high,
        baseline_cw=sum(cw_b), judge_cw=sum(cw_j),
        cw_p_value=mcnemar_exact(sum(x and not y for x, y in zip(cw_b, cw_j)),
                                 sum(y and not x for x, y in zip(cw_b, cw_j))))


def pool(reports: list[EvalReport]) -> EvalReport:
    """One report holding the pairs of several reports (e.g. two school pairs), courses kept distinct."""
    out = EvalReport(method=reports[0].method if reports else "baseline")
    for i, r in enumerate(reports):
        for p in r.pairs:
            out.pairs.append(PairResult(**{**p.__dict__, "source_code": f"{i}:{p.source_code}"}))
        out.cost_usd += r.cost_usd
    return out


def guess_schools(ground_truth: Path, schools: list[str]) -> tuple[Optional[str], Optional[str]]:
    """(source, target) school a ground-truth file belongs to: the loaded catalogs that contain the
    most of its source codes and of its target codes. None where no catalog contains any."""
    rows, _ = load_ground_truth(ground_truth, include_unverified=True)
    catalogs = {s: catalog_ingest.load(s) for s in schools}

    def best(codes: set[str]) -> Optional[str]:
        scores = {s: sum(catalog_ingest.find(cat, c) is not None for c in codes) for s, cat in catalogs.items()}
        top = max(scores.values(), default=0)
        return next((s for s, n in scores.items() if n == top), None) if top else None

    source = best({r["source_code"] for r in rows})
    target = best({r["target_code"] for r in rows if r["target_code"].strip().upper() != "NONE"})
    return source, (target if target != source else None)
