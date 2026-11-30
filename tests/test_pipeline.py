import pytest
from pydantic import ValidationError

from creditbridge import baseline, catalog_ingest, evaluate, transcript, usage_log
from creditbridge.schemas import TranscriptCourse, code_keys, infer_level

from .conftest import FIX


# --- course codes ----------------------------------------------------------
@pytest.mark.parametrize("a,b", [("CIS/CSC-5", "CSC 5"), ("CS 010A", "cs10a"), ("MAT-1A", "MAT 1A")])
def test_codes_match_across_formats(a, b):
    assert code_keys(a) & code_keys(b)


def test_different_codes_do_not_match():
    assert not code_keys("CS 010A") & code_keys("CS 010B")


def test_level_rules():
    assert infer_level("CS 061", "uc") == "lower"
    assert infer_level("CS 153", "uc") == "upper"
    assert infer_level("CSE 3100", "csu") == "upper"
    assert infer_level("CSC-17C", "community_college") == "lower"


# --- validation -------------------------------------------------------------
def test_rejects_impossible_units():
    with pytest.raises(ValidationError):
        TranscriptCourse(code="CS 1", title="Intro", units=45)


def test_rejects_unknown_grade():
    with pytest.raises(ValidationError):
        TranscriptCourse(code="CS 1", title="Intro", grade="Z")


# --- verbatim guardrail -----------------------------------------------------
def test_verbatim_check_ignores_line_breaks_and_hyphenation():
    source = catalog_ingest.normalize("Introduction to pro-\ngramming   in\nC++.")
    assert catalog_ingest.normalize("Introduction to programming in C++.") in source


def test_verbatim_check_catches_paraphrase():
    source = catalog_ingest.normalize("Introduction to programming in C++.")
    assert catalog_ingest.normalize("An intro to C++ programming.") not in source


def test_chunks_overlap_and_cover_everything():
    text = "\n\n".join(f"paragraph {i} " * 40 for i in range(200))
    chunks = catalog_ingest.chunk_text(text, size=5000, overlap=500)
    assert len(chunks) > 1 and chunks[0][:50] == text[:50] and chunks[-1].strip().endswith(text.strip()[-30:])


# --- ingestion --------------------------------------------------------------
def test_ingest_filters_subjects():
    rep = catalog_ingest.ingest((FIX / "demo_valley_college.txt").read_text(), school="X",
                                school_type="community_college", subjects=["CSC", "MAT"])
    assert rep.filtered_subject == 1                     # ART-1 dropped
    assert all(c.verbatim_ok for c in rep.courses)


# --- transcript --------------------------------------------------------------
def test_transcript_extraction_from_text():
    text = ("Student: Test Person\nInstitution: Demo Valley College\nFall 2024\n"
            "CSC-5\nProgramming Concepts and Methodology I\n4.0\nA\n")
    tr, stats = transcript.extract(text)
    assert tr.courses[0].code == "CSC-5" and tr.courses[0].grade == "A" and stats.mock


def test_empty_transcript_is_rejected():
    with pytest.raises(ValueError):
        transcript.extract("   ")


# --- baseline + evaluation ----------------------------------------------------
def test_baseline_finds_obvious_match(demo_schools):
    src, tgt = demo_schools
    mr = baseline.match_course("CSC-11", "Assembly", source_school=src, target_school=tgt)
    assert mr.source_found_in_catalog
    assert mr.top1.code == "CS 061"
    assert len(mr.candidates) == 5
    sims = [c.similarity for c in mr.candidates]
    assert sims == sorted(sims, reverse=True)


def test_evaluation_scores_only_verified_rows(demo_schools):
    src, tgt = demo_schools
    rep = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt)
    assert rep.skipped_unverified == 1
    assert rep.n_equivalent == 8 and rep.n_none == 1
    assert rep.top3_accuracy >= rep.top1_accuracy > 0.5


def test_every_llm_call_is_logged():
    before = len(usage_log.all_calls())
    transcript.extract("Student: A\nFall 2024\nCSC-5\nIntro\n4.0\nB\n")
    assert len(usage_log.all_calls()) == before + 1
