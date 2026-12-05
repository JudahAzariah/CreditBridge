"""Rules, the end-to-end report, and the evaluation extras (mock mode)."""
import pytest

from creditbridge import baseline, config, evaluate, report, rules
from creditbridge.schemas import CatalogCourse, Transcript, TranscriptCourse

from .conftest import FIX


def _course(code, units, school="A College", stype="community_college", level="lower"):
    return CatalogCourse(school=school, school_type=stype, code=code, title="T", units=units, level=level,
                         description="Some description text.")


# --- rules ----------------------------------------------------------------------
def test_lower_division_cannot_match_upper_division():
    assert not rules.allowed(_course("CSC-5", 4), _course("CS 153", 4, "B Univ", "uc", "upper"))
    assert rules.allowed(_course("CSC-5", 4), _course("CS 010A", 4, "B Univ", "uc", "lower"))


def test_quarter_units_are_converted_before_comparing(monkeypatch):
    monkeypatch.setattr(config, "QUARTER_SCHOOLS", {"b univ"})
    assert rules.semester_units(4, "B Univ") == pytest.approx(2.67, abs=0.01)
    assert rules.units_ok(_course("CSC-17A", 3), _course("CS 010B", 4, "B Univ", "uc"))   # 3 vs 2.67
    assert not rules.units_ok(_course("LAB-1", 1), _course("CS 010B", 4, "B Univ", "uc"))  # 1 vs 2.67


def test_unknown_units_or_source_do_not_block():
    assert rules.units_ok(_course("CSC-5", None), _course("CS 010A", 4))
    assert rules.allowed(None, _course("CS 153", 4, level="upper"))


def test_rules_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "APPLY_RULES", False)
    assert rules.allowed(_course("CSC-5", 4), _course("CS 153", 4, level="upper"))


def test_retrieval_only_returns_candidates_that_pass_the_rules(demo_schools):
    src, tgt = demo_schools
    mr = baseline.match_course("CSC-5", "Programming", source_school=src, target_school=tgt)
    assert mr.candidates and all(c.level == "lower" for c in mr.candidates)


# --- report -----------------------------------------------------------------------
TRANSCRIPT = ("Student: Test Person\nInstitution: Demo Valley College\nFall 2024\n"
              "CSC-5\nProgramming Concepts and Methodology I\n4.0\nA\n"
              "CSC-11\nComputer Architecture and Assembly Language\n3.0\nB\n"
              "XYZ-999\nUnderwater Basket Weaving\n2.0\nA\n")


def test_report_end_to_end_buckets_every_course(demo_schools):
    src, tgt = demo_schools
    rep = report.run(TRANSCRIPT, target_school=tgt)
    assert rep.source_school == src                        # read off the transcript
    assert [r.code for r in rep.rows] == ["CSC-5", "CSC-11", "XYZ-999"]
    assert all(r.status in {"match", "partial", "none", "advisor"} for r in rep.rows)
    assert rep.rows[1].status == "match" and rep.rows[1].target_code == "CS 061"
    assert rep.rows[2].status == "advisor" and rep.rows[2].advisor_reason
    assert sum(rep.count(s) for s in ("match", "partial", "none", "advisor")) == 3
    assert rep.total_units == 9 and rep.units("advisor") == 2


def test_second_run_of_the_same_transcript_hits_the_cache(demo_schools):
    _, tgt = demo_schools
    report.run(TRANSCRIPT, target_school=tgt)
    again = report.run(TRANSCRIPT, target_school=tgt)
    assert again.cache_hits == 2 and again.llm_calls == 1   # only the extraction call remains


def test_report_needs_a_known_source_and_target(demo_schools):
    _, tgt = demo_schools
    with pytest.raises(ValueError):
        report.run(TRANSCRIPT.replace("Demo Valley College", "Nowhere U"), target_school=tgt)
    with pytest.raises(ValueError):
        report.from_transcript(Transcript(courses=[TranscriptCourse(code="CSC-5", title="P")]),
                               source_school="Demo Valley College", target_school="Nowhere U")


def test_markdown_report_shows_evidence_and_disclaimer(demo_schools):
    _, tgt = demo_schools
    md = report.to_markdown(report.run(TRANSCRIPT, target_school=tgt))
    assert "not an official" in md and "CS 061" in md and "Ask an advisor" in md and '"' in md


# --- evaluation extras ---------------------------------------------------------------
def test_split_is_stable_and_roughly_30_70():
    pairs = [(f"CSC-{i}", f"CS {i:03d}") for i in range(400)]
    tune = sum(evaluate.split_of(a, b) == "tune" for a, b in pairs)
    assert 80 < tune < 160
    assert evaluate.split_of("CSC-5", "CS 010A") == evaluate.split_of("csc-5", "cs 010a")


def test_tune_and_report_splits_partition_the_rows():
    gt = FIX / "demo_ground_truth.csv"
    all_rows, _ = evaluate.load_ground_truth(gt)
    tune, _ = evaluate.load_ground_truth(gt, split="tune")
    held, _ = evaluate.load_ground_truth(gt, split="report")
    assert len(tune) + len(held) == len(all_rows) == 9


def test_unverified_rows_can_be_scored_provisionally(demo_schools):
    src, tgt = demo_schools
    rep = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt,
                       include_unverified=True)
    assert len(rep.pairs) == 10 and rep.skipped_unverified == 0
    assert sum(not p.verified for p in rep.pairs) == 1


def test_confidently_wrong_never_counts_advisor_rows(demo_schools):
    src, tgt = demo_schools
    b = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt)
    j = evaluate.run(FIX / "demo_ground_truth.csv", source_school=src, target_school=tgt, method="judge")
    assert b.confidently_wrong == pytest.approx(1 - b.overall_accuracy)
    wrong_not_advisor = sum(not p.hit_top1 and p.status != "advisor" for p in j.pairs)
    assert j.confidently_wrong == pytest.approx(wrong_not_advisor / len(j.pairs))
    assert 0 <= j.advisor_rate <= 1


# --- saved reports and course detail -----------------------------------------------
def test_report_rows_carry_both_descriptions_for_the_detail_view(demo_schools):
    _, tgt = demo_schools
    row = report.run(TRANSCRIPT, target_school=tgt).rows[1]            # CSC-11 -> CS 061
    assert row.source_description and row.target_description
    assert row.considered and row.considered[0].startswith("CS 061")


def test_saved_report_round_trips_and_is_listed_newest_first(demo_schools):
    _, tgt = demo_schools
    first = report.run(TRANSCRIPT, target_school=tgt)
    first.created = "2026-01-01T09:00:00"
    report.save(first)
    second = report.run(TRANSCRIPT, target_school=tgt)
    second.created = "2026-01-02T09:00:00"
    report.save(second)
    assert first.id and first.id != second.id
    assert report.load(first.id).rows == first.rows
    ids = [r.id for r in report.list_saved()]
    assert ids.index(second.id) < ids.index(first.id)
    assert report.delete(first.id) and report.load(first.id) is None


def test_report_ids_cannot_be_used_as_paths():
    assert report.load("../../.env") is None and report.load("") is None
    assert not report.delete("../secrets")


# --- sequence detection ------------------------------------------------------------
def test_lettered_siblings_make_a_sequence_in_any_code_format():
    assert rules.in_sequence("CSC-17A", ["CSC-5", "CSC-17A", "CSC-17C"])
    assert rules.in_sequence("CS 010A", ["CS 10B"])                       # leading zeros ignored
    assert rules.in_sequence("CIS/CSC-18A", ["CSC-18B"])                   # cross-listed codes


def test_lone_letters_labs_and_plain_numbers_are_not_sequences():
    assert not rules.in_sequence("CSC-14A", ["CSC-14A", "CSC-12"])         # no 14B
    assert not rules.in_sequence("CS 161L", ["CS 161", "CS 161L"])         # lab next to lecture
    assert not rules.in_sequence("CSC-5", ["CSC-5", "CSC-17A"])            # no letter at all
    assert not rules.in_sequence("CS 010A", ["MATH 010B"])                 # different subject


def test_answered_accuracy_ignores_advisor_rows():
    rep = evaluate.EvalReport(pairs=[
        evaluate.PairResult("A", "X", "X", [], 0.9, True, True, True, status="match"),
        evaluate.PairResult("B", "Y", "Z", [], 0.9, False, False, True, status="advisor"),
        evaluate.PairResult("C", "NONE", "Z", [], 0.9, False, False, True, status="match"),
    ])
    assert rep.answered_accuracy == pytest.approx(0.5)
    assert rep.confidently_wrong == pytest.approx(1 / 3) and rep.advisor_rate == pytest.approx(1 / 3)


# --- block evaluation from combination rows ---------------------------------------
def _rows(*rows):
    keys = ["source_code", "target_code", "verified", "relation", "combo_with"]
    return [dict(zip(keys, r)) for r in rows]


def test_ground_truth_options_turn_and_or_rows_into_sets():
    rows = _rows(("CSC-17C", "CS 010B", "yes", "single", ""), ("CSC-18A", "CS 010B", "yes", "single", ""),
                 ("CSC-17C", "CS 010C", "yes", "combo", "CSC-18A"), ("CSC-18A", "CS 010C", "yes", "combo", "CSC-17C"),
                 ("MATH 36", "MATH 005A", "yes", "combo", "MATH 11 or MATH 9"), ("CSC-2", "NONE", "yes", "single", ""))
    opts = evaluate.ground_truth_options(rows)
    assert opts["CS10B"] == [frozenset({"CSC17C"}), frozenset({"CSC18A"})]
    assert opts["CS10C"] == [frozenset({"CSC17C", "CSC18A"})]                      # AND, recorded once
    assert set(opts["MATH5A"]) == {frozenset({"MATH36", "MATH11"}), frozenset({"MATH36", "MATH9"})}
    assert "NONE" not in opts


def test_evaluation_blocks_come_from_combination_rows_only(demo_schools):
    from creditbridge import catalog_ingest
    rows = _rows(("CSC-17C", "CS 010C", "yes", "combo", "CSC-17A"), ("CSC-5", "CS 010A", "yes", "single", ""))
    blocks = evaluate.evaluation_blocks(rows, catalog_ingest.load("Demo Valley College"))
    assert ("CSC-17A", "CSC-17C") in blocks and ("CSC-17A",) in blocks and ("CSC-17C",) in blocks
    assert not any("CSC-5" in b for b in blocks)                                    # single rows add no block


def test_block_report_counts_confident_errors_and_advisor_items():
    R = evaluate.RequirementResult
    rep = evaluate.BlockEvalReport(items=[
        R(("A",), "T1", True, True, [["A"]], [["A"]], 0.9, True),
        R(("A",), "T2", False, True, [["A"]], [], 0.9, True),
        R(("A",), "T3", True, False, [], [["A"]], 0.4, False)])
    assert rep.accuracy == pytest.approx(1 / 3)
    assert rep.confidently_wrong == pytest.approx(1 / 3) and rep.advisor_rate == pytest.approx(1 / 3)


# --- transferability (community colleges) -------------------------------------------
from creditbridge import catalog_ingest  # noqa: E402

RCC_LIKE = ("CSC-2\nSystems Analysis\nDescription: Business systems.\n3.00 Units\nPrerequisite: None.\nCSU\n"
            "CSC-5\nProgramming I\nDescription: Intro to C++.\n4.00 Units\nUC, CSU\n(C-ID: COMP 122)\n"
            "CSC-6\nDiscrete Math\nDescription: Logic and sets.\n3.00 Units\nPrerequisite: MATH 10\n"
            "CSC-20\nSystems Design\nDescription: Design.\n3.00 Units\nCSU\n")


def test_transfer_markers_are_read_per_course():
    notes = catalog_ingest.transfer_markers(RCC_LIKE, ["CSC-2", "CSC-5", "CSC-6", "CSC-20", "CSC-99"])
    assert notes == {"CSC-2": ["CSU"], "CSC-5": ["UC", "CSU"], "CSC-6": [], "CSC-20": ["CSU"], "CSC-99": None}


def test_transfer_markers_handle_windows_line_endings():
    notes = catalog_ingest.transfer_markers(RCC_LIKE.replace("\n", "\r\n"), ["CSC-2", "CSC-5", "CSC-6"])
    assert notes == {"CSC-2": ["CSU"], "CSC-5": ["UC", "CSU"], "CSC-6": []}


def test_catalog_without_markers_is_unknown_not_untransferable():
    text = "CSC-5\nProgramming I\nDescription: Intro.\n"
    assert catalog_ingest.transfer_markers(text, ["CSC-5"]) == {"CSC-5": None}


def test_csc2_is_not_confused_with_csc20():
    notes = catalog_ingest.transfer_markers("CSC-20\nX\nCSU\nCSC-2\nY\nUC, CSU\n", ["CSC-2", "CSC-20"])
    assert notes == {"CSC-2": ["UC", "CSU"], "CSC-20": ["CSU"]}


def _cc(transfers_to):
    return _course("CSC-6", 3).model_copy(update={"transfers_to": transfers_to})


def test_transfer_rule_by_target_system(monkeypatch):
    uc, csu = _course("CS 011", 4, "B Univ", "uc"), _course("CS 101", 3, "C State", "csu")
    priv = _course("CS 101", 3, "D Private", "private")
    assert not rules.allowed(_cc([]), uc) and not rules.allowed(_cc(["CSU"]), uc)
    assert rules.allowed(_cc(["UC", "CSU"]), uc) and rules.allowed(_cc(["CSU"]), csu)
    assert not rules.allowed(_cc([]), csu)
    assert rules.allowed(_cc([]), priv)                              # no marker system for private schools
    assert rules.allowed(_cc(None), uc)                              # unknown never blocks
    monkeypatch.setattr(config, "TRANSFER_RULE", False)
    assert rules.allowed(_cc([]), uc)


def test_ingest_reads_markers_for_community_colleges_only():
    text = "CSC-5 - Programming I (4 units)\nIntroduction to programming in C++ with loops.\nUC, CSU\n"
    cc = catalog_ingest.ingest(text, school="Y College", school_type="community_college")
    uni = catalog_ingest.ingest(text, school="Z Univ", school_type="uc")
    assert cc.courses[0].transfers_to == ["UC", "CSU"] and uni.courses[0].transfers_to is None


def test_untransferable_course_gets_no_equivalent_without_an_llm_call(demo_schools):
    from creditbridge import judge, usage_log
    src, tgt = demo_schools
    catalog = [c.model_copy(update={"transfers_to": ["CSU"]}) if c.code == "CSC-11" else c
               for c in catalog_ingest.load(src)]
    before = len(usage_log.all_calls())
    j = judge.judge_course("CSC-11", "Assembly", source_school=src, target_school=tgt, source_catalog=catalog)
    assert len(usage_log.all_calls()) == before                      # no judge call
    assert not j.judged and j.status == "none" and j.confidence == 1.0
    assert "transferable to CSU only" in j.reasoning and j.candidates == []


def test_a_course_we_did_not_keep_does_not_lend_its_marker():
    text = "CSC-6\nDiscrete Math\nNo marker here.\nCIS-1A\nIntro to CIS\nUC, CSU\n"    # CIS-1A filtered out
    assert catalog_ingest.transfer_markers(text, ["CSC-6"]) == {"CSC-6": []}


def test_merge_adds_only_new_courses_and_keeps_existing_records():
    old = [_course("CSC-5", 4), _course("CSC-7", 3)]
    new = [_course("CSC 5", 9).model_copy(update={"description": "changed"}), _course("MATH-C2210", 4)]
    merged, added = catalog_ingest.merge(old, new)
    assert added == 1 and [c.code for c in merged] == ["CSC-5", "CSC-7", "MATH-C2210"]
    assert merged[0] is old[0] and merged[0].units == 4                     # existing record untouched


# --- baseline vs judge statistics ----------------------------------------------------
def test_mcnemar_exact_matches_known_values():
    assert evaluate.mcnemar_exact(0, 0) == 1.0
    assert evaluate.mcnemar_exact(0, 6) == pytest.approx(2 / 64)            # 2 * 0.5^6
    assert evaluate.mcnemar_exact(5, 5) == 1.0
    assert evaluate.mcnemar_exact(1, 9) == pytest.approx(0.021484375)       # 2 * (1 + 10) / 1024


def test_wilson_interval_contains_the_estimate_and_stays_in_bounds():
    low, high = evaluate.wilson(7, 10)
    assert 0 <= low < 0.7 < high <= 1
    assert evaluate.wilson(0, 10)[0] == 0.0 and evaluate.wilson(10, 10)[1] == 1.0


def test_bootstrap_interval_is_reproducible_and_brackets_the_difference():
    a, b = [1, 0, 0, 1, 0, 0, 1, 0], [1, 1, 1, 1, 0, 1, 1, 0]
    first, second = evaluate.bootstrap_diff(a, b), evaluate.bootstrap_diff(a, b)
    assert first == second and first[0] <= 3 / 8 <= first[1]


def _pr(code, hit, status="match"):
    return evaluate.PairResult(code, "X", "X" if hit else "Y", [], 0.9, hit, hit, True, status=status)


def test_compare_pairs_courses_and_counts_discordant_ones():
    base = evaluate.EvalReport(pairs=[_pr("A", True), _pr("B", False), _pr("C", False), _pr("D", True)])
    judge = evaluate.EvalReport(method="judge", pairs=[_pr("A", True), _pr("B", True), _pr("C", False, "advisor"),
                                                       _pr("D", False)])
    c = evaluate.compare(base, judge)
    assert (c.n, c.baseline_correct, c.judge_correct, c.only_baseline, c.only_judge) == (4, 2, 2, 1, 1)
    assert c.baseline_cw == 2 and c.judge_cw == 1                           # C went to an advisor
    assert c.p_value == 1.0 and c.diff == 0.0


def test_pool_keeps_courses_from_different_school_pairs_apart():
    r1 = evaluate.EvalReport(pairs=[_pr("CSC-5", True)])
    r2 = evaluate.EvalReport(pairs=[_pr("CSC-5", False)])
    pooled = evaluate.pool([r1, r2])
    assert len(pooled.pairs) == 2 and len({p.source_code for p in pooled.pairs}) == 2


def test_assign_splits_is_exactly_30_percent_and_stable():
    codes = [f"CSC-{i}" for i in range(37)]
    halves = evaluate.assign_splits(codes)
    assert sum(v == "tune" for v in halves.values()) == round(0.3 * 37)
    assert evaluate.assign_splits(reversed(codes)) == halves                 # order does not matter
    assert evaluate.assign_splits(["CSC-5", "csc 5"]) == {"CSC5": "report"}  # same course, one key


# --- end-to-end benchmark helpers ------------------------------------------------------
from creditbridge import benchmark  # noqa: E402


def _catalog(n=12):
    return [_course(f"CSC-{i}", 3) for i in range(1, n + 1)]


def test_benchmark_plans_are_reproducible_and_well_formed():
    a = benchmark.plan("bench_01", _catalog(), school="A College", target_school="B Univ", seed=5)
    b = benchmark.plan("bench_01", _catalog(), school="A College", target_school="B Univ", seed=5)
    assert a == b and 4 <= len(a.courses) <= 9
    assert all(c.grade in benchmark.GRADES and c.term in benchmark.TERMS for c in a.courses)
    assert benchmark.TranscriptPlan.from_dict(a.to_dict()) == a


def test_extraction_score_counts_matches_fields_and_mistakes():
    p = benchmark.TranscriptPlan("t", "S", "Riverside City College", "UC Riverside", [
        benchmark.PlannedCourse("CSC-5", "Programming I", 4.0, "A", "Fall 2024"),
        benchmark.PlannedCourse("MATH-10", "Precalculus", 5.0, "B", "Fall 2024"),
        benchmark.PlannedCourse("ENG-1A", "English", 4.0, "A-", "Spring 2025", in_catalog=False)])
    tr = Transcript(school="Riverside City College", courses=[
        TranscriptCourse(code="CSC 5", title="Programming I", units=4.0, grade="A", term="Fall 2024"),
        TranscriptCourse(code="MATH-10", title="Precalculus", units=3.0, grade="B", term="Fall 2024"),
        TranscriptCourse(code="CSC-99", title="Invented", units=3.0, grade="A", term="Fall 2024")])
    s = benchmark.score_extraction(p, tr)
    assert (s.expected, s.extracted, s.matched, s.units_ok, s.grade_ok, s.term_ok) == (3, 3, 2, 1, 2, 2)
    assert s.missing == ["ENG-1A"] and s.extra == ["CSC-99"] and s.school_ok
    assert s.recall == pytest.approx(2 / 3) and s.precision == pytest.approx(2 / 3)


def test_percentile_nearest_rank():
    assert benchmark.percentile([], 50) is None
    assert benchmark.percentile([5, 1, 3], 50) == 3 and benchmark.percentile(list(range(1, 11)), 90) == 9


def test_guess_schools_reads_the_schools_off_a_ground_truth_file(demo_schools, tmp_path):
    gt = tmp_path / "gt.csv"
    gt.write_text("source_code,target_code,verified\nCSC-5,CS 010A,yes\nCSC-11,CS 061,yes\nCSC-21,NONE,yes\n",
                  encoding="utf-8")
    schools = ["Demo State University", "Demo Valley College"]
    assert evaluate.guess_schools(gt, schools) == ("Demo Valley College", "Demo State University")
    assert evaluate.guess_schools(gt, ["Demo Valley College"]) == ("Demo Valley College", None)
