"""The LLM judge: mock-mode behaviour, plus the guardrails against a fake Claude client."""
from types import SimpleNamespace

import pytest

from creditbridge import baseline, cache, catalog_ingest, config, evaluate, judge, llm, usage_log
from creditbridge.schemas import TranscriptCourse

from .conftest import FIX


def _resp(payload):
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="save_verdict", input=payload)],
        usage=SimpleNamespace(input_tokens=900, output_tokens=120),
    )


@pytest.fixture
def real_mode(monkeypatch):
    monkeypatch.setattr(config, "MOCK_LLM", False)
    monkeypatch.setattr(config, "CACHE", False)          # each test must reach the fake client
    monkeypatch.setattr(llm, "_client", lambda: object())


def _match(demo_schools, code="CSC-11"):
    src, tgt = demo_schools
    catalog = catalog_ingest.load(src)
    m = baseline.match_course(code, code, source_school=src, target_school=tgt, source_catalog=catalog)
    return m, catalog_ingest.find(catalog, code), tgt


def _verdict(**over):
    base = dict(match_type="equivalent", equivalent_code="CS 061", ranking=["CS 061"], confidence=0.9,
                reasoning="Both cover machine organization and assembly language programming.")
    return {**base, **over}


# --- mock mode ----------------------------------------------------------------
def test_judge_picks_a_candidate_and_quotes_evidence(demo_schools):
    src, tgt = demo_schools
    j = judge.judge_course("CSC-11", "Assembly", source_school=src, target_school=tgt)
    assert j.judged and j.predicted_code == "CS 061"
    assert j.evidence_ok and j.source_evidence and j.target_evidence
    assert j.ranking[0] == "CS 061" and sorted(j.ranking) == sorted(c.code for c in j.candidates)


def test_judge_is_not_called_without_a_source_description(demo_schools):
    src, tgt = demo_schools
    j = judge.judge_course("XYZ-999", "Underwater Basket Weaving", source_school=src, target_school=tgt)
    assert not j.judged and j.predicted_code is None and j.cost_usd == 0


def test_judge_transcript_returns_one_verdict_per_course(demo_schools):
    src, tgt = demo_schools
    courses = [TranscriptCourse(code="CSC-5", title="Programming I"),
               TranscriptCourse(code="MAT-1A", title="Calculus I")]
    seen = []
    out = judge.judge_transcript(courses, source_school=src, target_school=tgt,
                                 progress=lambda i, n: seen.append((i, n)))
    assert [j.source_code for j in out] == ["CSC-5", "MAT-1A"] and seen == [(1, 2), (2, 2)]


def test_prompt_contains_source_and_every_candidate(demo_schools):
    m, source, tgt = _match(demo_schools)
    prompt = judge.build_prompt(source, m.candidates, tgt)
    assert prompt.count("<candidate code=") == len(m.candidates) and '<source code="CSC-11">' in prompt


# --- guardrails (real path, fake client) ---------------------------------------
def test_code_formats_are_mapped_onto_the_candidate(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(equivalent_code="cs61")))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.predicted_code == "CS 061" and j.cost_usd > 0


def test_invented_course_code_is_rejected_and_retried(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    sent = []

    def fake_create(client, *, system, messages, tool, max_tokens):
        sent.append(messages)
        return _resp(_verdict(equivalent_code="CS 999") if len(sent) == 1
                     else _verdict(match_type="none", equivalent_code=None))

    monkeypatch.setattr(llm, "_create", fake_create)
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert len(sent) == 2 and "not one of the candidates" in sent[1][-1]["content"][-1]["text"]
    assert j.predicted_code is None and j.status == "none"


def test_match_type_must_agree_with_the_code(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(match_type="none")))
    with pytest.raises(llm.LLMError):                    # "none" but still names CS 061
        judge.judge_match(m, source=source, target_school=tgt)


def test_invented_course_code_twice_raises(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(equivalent_code="CS 999")))
    with pytest.raises(llm.LLMError):
        judge.judge_match(m, source=source, target_school=tgt)


def test_fabricated_evidence_is_flagged(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(
        _verdict(source_evidence="quantum teleportation of llamas")))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert not j.evidence_ok and j.status == "advisor" and "quoted" in j.advisor_reason


# --- match types and advisor routing ------------------------------------------------
def test_confident_equivalent_is_reported_as_a_match(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict()))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "match" and j.match_type == "equivalent" and j.advisor_reason is None


def test_low_confidence_goes_to_an_advisor(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(confidence=0.4)))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "advisor" and j.predicted_code == "CS 061" and "confidence" in j.advisor_reason


def test_partial_match_keeps_the_candidate_but_is_not_a_match(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(match_type="partial")))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "partial" and j.predicted_code == "CS 061"


def test_unknown_course_goes_to_an_advisor(demo_schools):
    src, tgt = demo_schools
    j = judge.judge_course("XYZ-999", "Underwater Basket Weaving", source_school=src, target_school=tgt)
    assert j.status == "advisor" and "not in the source catalog" in j.advisor_reason


# --- cache ---------------------------------------------------------------------------
def test_second_judgement_of_the_same_pair_is_served_from_cache(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools, "CSC-17C")
    monkeypatch.setattr(config, "CACHE", True)
    cache.clear()
    calls = []
    target = m.candidates[0].code

    def fake_create(*a, **k):
        calls.append(1)
        return _resp(_verdict(equivalent_code=target, ranking=[target]))

    monkeypatch.setattr(llm, "_create", fake_create)
    first = judge.judge_match(m, source=source, target_school=tgt)
    second = judge.judge_match(m, source=source, target_school=tgt)
    assert len(calls) == 1 and not first.cached and second.cached
    assert first.cost_usd > 0 and second.cost_usd == 0
    assert second.predicted_code == first.predicted_code and second.status == first.status
    assert "cache hit" in usage_log.all_calls()[0]["note"]


def test_cache_key_changes_with_model_and_prompt():
    assert cache.key("m1", "s", "u") != cache.key("m2", "s", "u") != cache.key("m2", "s", "u2")


def test_real_quotes_pass_the_evidence_check(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools)
    target = next(c for c in m.candidates if c.code == "CS 061")
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(
        source_evidence=source.description[:40].upper(), target_evidence=target.description[:40])))
    assert judge.judge_match(m, source=source, target_school=tgt).evidence_ok


# --- evaluation ------------------------------------------------------------------
def test_judge_evaluation_uses_the_same_rows_as_the_baseline(demo_schools):
    src, tgt = demo_schools
    b = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt)
    j = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt, method="judge")
    assert j.method == "judge" and len(j.pairs) == len(b.pairs) == 9
    assert j.top3_accuracy >= j.top1_accuracy > 0.5
    assert 0 <= j.overall_accuracy <= 1


def test_unknown_eval_method_is_rejected(demo_schools):
    src, tgt = demo_schools
    with pytest.raises(ValueError):
        evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt, method="vibes")


# --- sequence review ---------------------------------------------------------------
# Demo Valley College has CSC-17A and CSC-17C; Demo State University has CS 010A/010B/010C.
def _seq_target(m):
    return next(c.code for c in m.candidates if c.code.startswith("CS 010"))


def test_confident_sequence_to_sequence_match_goes_to_an_advisor(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools, "CSC-17A")
    target = _seq_target(m)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(
        _verdict(equivalent_code=target, ranking=[target], confidence=0.95)))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "advisor" and "sequence" in j.advisor_reason
    assert j.predicted_code == target and j.match_type == "equivalent"   # the verdict itself is kept


def test_none_verdict_for_a_sequence_course_goes_to_an_advisor(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools, "CSC-17A")
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(
        _verdict(match_type="none", equivalent_code=None, confidence=0.95)))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "advisor" and "sequence" in j.advisor_reason


def test_sequence_review_can_be_switched_off(demo_schools, real_mode, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_REVIEW", False)
    m, source, tgt = _match(demo_schools, "CSC-17A")
    target = _seq_target(m)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(
        _verdict(equivalent_code=target, ranking=[target], confidence=0.95)))
    assert judge.judge_match(m, source=source, target_school=tgt).status == "match"


def test_course_outside_any_sequence_is_not_affected(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools, "CSC-11")                       # no CSC-11A/11B
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(_verdict(confidence=0.95)))
    j = judge.judge_match(m, source=source, target_school=tgt)
    assert j.status == "match" and j.advisor_reason is None


def test_low_confidence_reason_wins_over_sequence_reason(demo_schools, real_mode, monkeypatch):
    m, source, tgt = _match(demo_schools, "CSC-17A")
    target = _seq_target(m)
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(
        _verdict(equivalent_code=target, ranking=[target], confidence=0.3)))
    assert "confidence" in judge.judge_match(m, source=source, target_school=tgt).advisor_reason


# --- sequence-level (block) matching ------------------------------------------------
from creditbridge import sequence  # noqa: E402
from creditbridge.schemas import BlockRequirement, BlockVerdict  # noqa: E402


def _flagged(demo_schools, code):
    """A result the sequence rule sent to an advisor, built from retrieval alone (no LLM call)."""
    from creditbridge.schemas import JudgedMatch
    src, tgt = demo_schools
    m = baseline.match_course(code, code, source_school=src, target_school=tgt)
    return JudgedMatch(source_code=m.source_code, source_title=m.source_title, source_found_in_catalog=True,
                       candidates=m.candidates, ranking=[c.code for c in m.candidates],
                       sequence=True, status="advisor", advisor_reason="sequence")


def _block_resp(reqs):
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_b", name="save_block_verdict",
                                 input={"requirements": reqs})],
        usage=SimpleNamespace(input_tokens=2000, output_tokens=300))


def _req(target, options, conf=0.9, evidence=None):
    return {"target_code": target, "options": options, "confidence": conf,
            "reasoning": "Block reasoning for the test.", "target_evidence": evidence}


def test_flagged_courses_sharing_a_target_sequence_form_one_block(demo_schools):
    src, tgt = demo_schools
    a, c = _flagged(demo_schools, "CSC-17A"), _flagged(demo_schools, "CSC-17C")
    blocks = sequence.build_blocks([a, c], catalog_ingest.load(src), catalog_ingest.load(tgt))
    assert len(blocks) == 1 and blocks[0].source_codes == ["CSC-17A", "CSC-17C"]
    codes = [t.code for t in blocks[0].target_courses]
    assert {"CS 010A", "CS 010B", "CS 010C"} <= set(codes)          # whole sequence, not just the top-5


def test_block_maps_alone_together_and_none_onto_each_course(demo_schools, real_mode, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DECIDE", True)                  # "decide" mode
    src, tgt = demo_schools
    a, c = _flagged(demo_schools, "CSC-17A"), _flagged(demo_schools, "CSC-17C")
    blocks = sequence.build_blocks([a, c], catalog_ingest.load(src), catalog_ingest.load(tgt))
    targets = [t.code for t in blocks[0].target_courses]
    reqs = [_req(t, []) for t in targets if t not in ("CS 010B", "CS 010C")]
    reqs += [_req("CS 010B", [["CSC-17A"]]), _req("CS 010C", [["CSC-17A", "CSC-17C"]])]
    monkeypatch.setattr(llm, "_create", lambda *a_, **k: _block_resp(reqs))
    sequence.resolve([a, c], source_school=src, target_school=tgt)
    assert a.status == "match" and a.predicted_code == "CS 010B" and a.match_type == "equivalent"
    assert c.status == "partial" and c.predicted_code == "CS 010C" and "together with CSC-17A" in c.reasoning
    assert "CS 010C ← CSC-17A + CSC-17C" in a.block and a.cost_usd > 0 and c.cost_usd == 0


def test_low_confidence_block_keeps_the_course_with_an_advisor(demo_schools, real_mode, monkeypatch):
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    targets = [t.code for t in sequence.build_blocks([a], catalog_ingest.load(src),
                                                     catalog_ingest.load(tgt))[0].target_courses]
    reqs = [_req(t, [["CSC-17A"]] if t == "CS 010B" else [], conf=0.4) for t in targets]
    monkeypatch.setattr(llm, "_create", lambda *a_, **k: _block_resp(reqs))
    sequence.resolve([a], source_school=src, target_school=tgt)
    assert a.status == "advisor" and "not confidently" in a.advisor_reason


def test_block_verdict_with_an_unknown_course_is_retried_then_falls_back(demo_schools, real_mode, monkeypatch):
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    targets = [t.code for t in sequence.build_blocks([a], catalog_ingest.load(src),
                                                     catalog_ingest.load(tgt))[0].target_courses]
    calls = []

    def fake(*a_, **k):
        calls.append(1)
        return _block_resp([_req(t, [["CSC-99"]]) for t in targets])    # CSC-99 is not in the block

    monkeypatch.setattr(llm, "_create", fake)
    sequence.resolve([a], source_school=src, target_school=tgt)
    assert len(calls) == 2 and a.status == "advisor" and "could not be judged as a block" in a.advisor_reason


def test_block_verdict_must_cover_every_target_course(demo_schools, real_mode, monkeypatch):
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    monkeypatch.setattr(llm, "_create", lambda *a_, **k: _block_resp([_req("CS 010B", [["CSC-17A"]])]))
    sequence.resolve([a], source_school=src, target_school=tgt)
    assert a.status == "advisor"


def test_fabricated_block_evidence_goes_to_an_advisor(demo_schools, real_mode, monkeypatch):
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    targets = [t.code for t in sequence.build_blocks([a], catalog_ingest.load(src),
                                                     catalog_ingest.load(tgt))[0].target_courses]
    reqs = [_req(t, [["CSC-17A"]] if t == "CS 010B" else [], evidence="quantum llamas" if t == "CS 010B" else None)
            for t in targets]
    monkeypatch.setattr(llm, "_create", lambda *a_, **k: _block_resp(reqs))
    sequence.resolve([a], source_school=src, target_school=tgt)
    assert a.status == "advisor" and "quoted" in a.advisor_reason


def test_advise_mode_shows_the_block_fit_but_keeps_the_advisor(demo_schools, real_mode, monkeypatch):
    assert config.SEQUENCE_MODE == "advise" and not config.SEQUENCE_DECIDE  # the shipped default
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    targets = [t.code for t in sequence.build_blocks([a], catalog_ingest.load(src),
                                                     catalog_ingest.load(tgt))[0].target_courses]
    reqs = [_req(t, [["CSC-17A"]] if t == "CS 010B" else []) for t in targets]
    monkeypatch.setattr(llm, "_create", lambda *a_, **k: _block_resp(reqs))
    sequence.resolve([a], source_school=src, target_school=tgt)
    assert a.status == "advisor" and a.predicted_code == "CS 010B" and a.block
    assert "closest fit is CS 010B" in a.advisor_reason


def test_transcript_resolves_sequence_courses_and_leaves_normal_ones_alone(demo_schools, monkeypatch):
    src, tgt = demo_schools
    courses = [TranscriptCourse(code="CSC-11", title="Assembly"), TranscriptCourse(code="CSC-17A", title="P2"),
               TranscriptCourse(code="CSC-17C", title="DS")]
    on = judge.judge_transcript(courses, source_school=src, target_school=tgt)
    assert on[0].status == "match" and on[0].block is None and not on[0].sequence    # normal course
    assert all(j.sequence and j.block for j in on[1:])                               # judged as a block
    monkeypatch.setattr(config, "SEQUENCE_MATCHING", False)
    off = judge.judge_transcript(courses, source_school=src, target_school=tgt)
    assert [j.status for j in off[1:]] == ["advisor", "advisor"] and off[0].status == "match"


def test_block_search_finds_a_target_sequence_no_member_shortlisted(demo_schools):
    src, tgt = demo_schools
    a = _flagged(demo_schools, "CSC-17A")
    a.candidates = []                                                   # shortlist says nothing
    without = sequence.build_blocks([a], catalog_ingest.load(src), catalog_ingest.load(tgt))
    with_search = sequence.build_blocks([a], catalog_ingest.load(src), catalog_ingest.load(tgt), tgt)
    assert without == [] and with_search
    assert {"CS 010A", "CS 010B", "CS 010C"} <= {t.code for t in with_search[0].target_courses}


# --- one failing course does not sink the report ------------------------------------
def test_a_failing_course_goes_to_an_advisor_and_the_rest_still_finish(demo_schools, monkeypatch):
    src, tgt = demo_schools
    real = judge.judge_match

    def flaky(m, **kw):
        if m.source_code == "CSC-5":
            raise llm.LLMError("Could not reach the Claude API.")
        return real(m, **kw)

    monkeypatch.setattr(judge, "judge_match", flaky)
    courses = [TranscriptCourse(code="CSC-5", title="P1"), TranscriptCourse(code="CSC-11", title="Assembly")]
    out = judge.judge_transcript(courses, source_school=src, target_school=tgt)
    assert out[0].status == "advisor" and "could not judge" in out[0].advisor_reason and not out[0].judged
    assert out[1].status == "match"
