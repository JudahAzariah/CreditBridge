"""CreditBridge app.

Run:  streamlit run app.py

Student pages:   Dashboard -> Start evaluation (schools, upload, review, analyze) -> Results
Pipeline lab:    one page per pipeline step (catalogs, transcript, match, accuracy, cost)

The pages only call the existing backend in creditbridge/. No pipeline logic lives here.
"""
from __future__ import annotations

import html
import json
import re
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from creditbridge import (baseline, cache, catalog_ingest, config, evaluate, index, judge, report, transcript,
                          usage_log)
from creditbridge.llm import LLMError
from creditbridge.pdf_text import read_text
from creditbridge.schemas import Transcript, TranscriptCourse

st.set_page_config(page_title="CreditBridge", page_icon="🌉", layout="wide")


@st.cache_resource(show_spinner=False)
def _warm_up() -> bool:
    """Load the embedding model and vector index in the background, once per server, so the first
    analysis does not wait for them."""
    import threading

    def work() -> None:
        try:
            for school in catalog_ingest.list_schools():
                if index.is_built(school):
                    index.search(school, "warm up", k=1)
        except Exception:      # warming up is best effort; the real request reports any problem
            pass

    threading.Thread(target=work, daemon=True).start()
    return True


_warm_up()

# --------------------------------------------------------------------------- look and feel
STATUS = {   # key: (label, icon, text colour, background)
    "match": ("Match", "✓", "#0F5F5A", "#DDF1EE"),
    "partial": ("Partial", "◐", "#8A5A0B", "#FBEFD5"),
    "none": ("None", "✕", "#475569", "#E8EDF2"),
    "advisor": ("Advisor Review", "?", "#A23B24", "#FBE3DC"),
}
STATUS_ORDER = ["match", "partial", "none", "advisor"]
STATUS_HELP = {
    "match": "An equivalent course was found, with quoted evidence from both catalogs.",
    "partial": "Overlaps a course at the target school, but would not satisfy it on its own.",
    "none": "Nothing equivalent was found in the target catalog.",
    "advisor": "CreditBridge is not sure enough to answer. Take this one to an advisor.",
}
STATUS_ICON = {"match": "✅", "partial": "🟡", "none": "🚫", "advisor": "🧑‍🏫"}   # used by the lab pages

st.markdown("""
<style>
.block-container {padding-top: 3.4rem; max-width: 1180px;}
h1, h2, h3 {letter-spacing: -0.4px;}
.cb-kicker {color:#B7791F; font-weight:700; letter-spacing:2px; font-size:0.78rem; text-transform:uppercase;}
.cb-hero {background:linear-gradient(120deg,#0B1F2A 0%,#123746 60%,#1B7F79 140%); color:#F3FAF9;
          border-radius:18px; padding:34px 36px; margin-bottom:8px;}
.cb-hero h1 {color:#FFFFFF; font-size:2.3rem; margin:6px 0 8px 0; padding:0;}
.cb-hero p {color:#C9E3E0; font-size:1.05rem; margin:0; max-width:640px;}
.cb-card {border:1px solid #D9E6E4; border-radius:14px; padding:16px 18px; background:#FFFFFF; height:100%;}
.cb-card .n {font-size:1.9rem; font-weight:750; line-height:1.1; color:#0F2A36;}
.cb-card .l {font-size:0.78rem; color:#5B7280; text-transform:uppercase; letter-spacing:0.6px; font-weight:650;
             overflow-wrap:normal; word-break:normal; hyphens:none;}
.cb-grid {display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:12px; margin:4px 0 8px 0;}
.cb-card .s {font-size:0.88rem; color:#5B7280; margin-top:4px;}
.cb-pill {display:inline-block; padding:3px 11px; border-radius:999px; font-size:0.8rem; font-weight:700;
          white-space:nowrap;}
.cb-steps {display:flex; gap:8px; margin:6px 0 22px 0; flex-wrap:wrap;}
.cb-step {flex:1 1 150px; border-radius:12px; padding:10px 14px; background:#EEF5F4; color:#5B7280;
          font-weight:650; font-size:0.92rem; border:1px solid transparent;}
.cb-step b {display:inline-block; width:22px; height:22px; line-height:22px; text-align:center; border-radius:50%;
            background:#C9DAD7; color:#0F2A36; margin-right:8px; font-size:0.8rem;}
.cb-step.on {background:#FFFFFF; color:#0F2A36; border-color:#1B7F79;}
.cb-step.on b {background:#1B7F79; color:#FFFFFF;}
.cb-step.done {color:#0F5F5A;}
.cb-step.done b {background:#0F5F5A; color:#FFFFFF;}
.cb-bar {display:flex; height:14px; border-radius:999px; overflow:hidden; background:#E8EDF2; margin:4px 0 6px 0;}
.cb-bar div {height:100%;}
.cb-row {display:flex; align-items:center; gap:14px; flex-wrap:wrap;}
.cb-row .code {font-weight:750; color:#0F2A36; min-width:84px;}
.cb-row .title {color:#0F2A36;}
.cb-row.to {margin-top:6px; padding-left:2px;}
.cb-row .arrow {color:#8AA0A8;}
.cb-row .muted {color:#5B7280; font-size:0.88rem;}
.cb-quote {border-left:4px solid #1B7F79; background:#F3FAF9; padding:10px 14px; border-radius:0 10px 10px 0;
           margin:8px 0; color:#0F2A36;}
.cb-desc {background:#F7FAFA; border:1px solid #D9E6E4; border-radius:12px; padding:14px 16px; color:#22404C;
          font-size:0.95rem; line-height:1.55;}
.cb-desc mark {background:#FCE9B8; color:#0F2A36; padding:1px 2px; border-radius:3px;}
.cb-note {color:#5B7280; font-size:0.86rem;}
.cb-mock {background:#F5B041; color:#0B1F2A; padding:8px 12px; border-radius:8px; font-weight:700;}
@media (max-width: 640px) {.cb-hero {padding:24px 20px;} .cb-hero h1 {font-size:1.8rem;}}
</style>""", unsafe_allow_html=True)

SCHOOL_TYPES = {"community_college": "Community college", "uc": "University of California",
                "csu": "Cal State", "private": "Private university"}


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def money(x: float) -> str:
    return f"${x:.4f}" if x < 1 else f"${x:.2f}"


def pill(status: str) -> str:
    label, icon, fg, bg = STATUS[status]
    return f'<span class="cb-pill" style="color:{fg};background:{bg}">{icon}&nbsp; {label}</span>'


def cards(*items: str) -> str:
    """Stat cards in a grid that drops to fewer columns on narrow screens."""
    return f'<div class="cb-grid">{"".join(items)}</div>'


def last_schools() -> tuple[str | None, str | None]:
    """Source and target of the most recent saved report, so a new evaluation starts where the last one did."""
    saved = report.list_saved()
    return (saved[0].source_school, saved[0].target_school) if saved else (None, None)


def default_source(schools: list[str]) -> str:
    """The community college with the fullest catalog (never a small test or demo catalog by accident)."""
    colleges = [s for s in schools if catalog_ingest.school_type(s) == "community_college"] or schools
    return max(colleges, key=lambda s: len(catalog_ingest.load(s)))


def catalog_years(courses) -> str:
    return ", ".join(sorted({c.catalog_year for c in courses if c.catalog_year}))


def card(label: str, number, sub: str = "", colour: str | None = None) -> str:
    style = f' style="color:{colour}"' if colour else ""
    return (f'<div class="cb-card"><div class="l">{esc(label)}</div><div class="n"{style}>{esc(number)}</div>'
            f'<div class="s">{esc(sub)}</div></div>')


def when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y · %I:%M %p").replace(" 0", " ")
    except ValueError:
        return iso or "—"


def transfer_label(course) -> str:
    if course is None or course.school_type != "community_college":
        return "—"
    return catalog_ingest.describe_transfer(course.transfers_to)


def target_choices(schools: list[str], source: str) -> list[str]:
    """Every school except the source, universities first (the usual transfer direction)."""
    return sorted((s for s in schools if s != source),
                  key=lambda s: catalog_ingest.school_type(s) == "community_college")


def highlight(description: str | None, quote: str | None) -> str:
    """The description as HTML, with the quoted evidence marked if it appears in it."""
    if not description:
        return '<span class="cb-note">No catalog description on file.</span>'
    if quote:
        words = [re.escape(w) for w in quote.strip(" .\"'").split()]
        m = re.search(r"\s+".join(words), description, flags=re.I) if words else None
        if m:
            return (esc(description[:m.start()]) + "<mark>" + esc(description[m.start():m.end()]) + "</mark>"
                    + esc(description[m.end():]))
    return esc(description)


def units_bar(rep: report.TransferReport) -> str:
    total = rep.total_units or 1
    parts = "".join(f'<div title="{STATUS[s][0]}: {rep.units(s):g} units" '
                    f'style="width:{100 * rep.units(s) / total:.2f}%;background:{STATUS[s][2]}"></div>'
                    for s in STATUS_ORDER if rep.units(s))
    return f'<div class="cb-bar">{parts}</div>'


def report_name(rep: report.TransferReport) -> str:
    who = f"{rep.student_name} · " if rep.student_name else ""
    return f"{who}{rep.source_school} → {rep.target_school} · {when(rep.created)}"


# --------------------------------------------------------------------------- sidebar (settings)
with st.sidebar:
    st.markdown("### 🌉 CreditBridge")
    st.caption("Know which credits transfer, before you enroll")
    if config.MOCK_LLM:
        st.markdown('<div class="cb-mock">MOCK MODE: no real LLM calls</div>', unsafe_allow_html=True)
    elif not config.ANTHROPIC_API_KEY:
        st.error("No API key found. Add ANTHROPIC_API_KEY to .env.")
    with st.expander("Settings"):
        st.write("**LLM:**", f"`{'mock' if config.MOCK_LLM else config.MODEL}`")
        embedder_kind = st.radio("Embeddings", ["bge", "tfidf"],
                                 index=0 if config.EMBEDDER == "bge" else 1,
                                 format_func=lambda k: "bge-small (semantic)" if k == "bge" else "TF-IDF (word overlap)")
        st.caption(f"Pricing for cost logs: ${config.PRICE_INPUT_PER_MTOK}/M in · ${config.PRICE_OUTPUT_PER_MTOK}/M out")


# =========================================================================== student pages
def page_dashboard():
    st.markdown("""<div class="cb-hero"><div class="cb-kicker" style="color:#F5B041">Transfer credit, predicted</div>
<h1>Know which credits transfer, before you enroll.</h1>
<p>Upload a transcript, pick where you are headed, and get a course-by-course prediction backed by
quotes from both schools' catalogs. When CreditBridge is not sure, it says so and sends you to an advisor.</p>
</div>""", unsafe_allow_html=True)

    schools = catalog_ingest.list_schools()
    saved = report.list_saved()
    if st.button("Start evaluation", type="primary", icon=":material/play_arrow:"):
        st.session_state.pop("wiz", None)
        st.switch_page(PAGE_EVALUATE)
    if len(schools) < 2:
        st.warning("Fewer than two school catalogs are loaded. Add catalogs under Pipeline lab → Catalogs first.")
    else:
        st.markdown(f'<span class="cb-note">{len(schools)} school catalogs ready: {esc(", ".join(schools))}</span>',
                    unsafe_allow_html=True)

    st.write("")
    latest = saved[0] if saved else None
    first = [card("Reports", len(saved), "saved transfer reports"),
             card("Courses", sum(len(r.rows) for r in saved), "analyzed across all reports")]
    if latest:
        rest = [card("Likely to transfer", f"{latest.units('match'):g} units",
                     f"of {latest.total_units:g} in your latest report", STATUS["match"][2]),
                card("Need an advisor", latest.count("advisor"), "courses in your latest report", STATUS["advisor"][2])]
    else:
        rest = [card("Likely to transfer", "—", "run an evaluation to see"),
                card("Need an advisor", "—", "run an evaluation to see")]
    st.markdown(cards(*first, *rest), unsafe_allow_html=True)

    st.write("")
    st.subheader("Your transfer reports")
    if not saved:
        st.info("No reports yet. Start an evaluation to create your first one.")
    for rep in saved[:8]:
        with st.container(border=True):
            a, b, c, d = st.columns([5, 3, 1.3, 1.5], vertical_alignment="center")
            a.markdown(f"**{esc(rep.source_school)} → {esc(rep.target_school)}**"
                       + (f" · {esc(rep.student_name)}" if rep.student_name else "")
                       + f'<br><span class="cb-note">{when(rep.created)} · {len(rep.rows)} courses · '
                         f'{rep.total_units:g} units</span>', unsafe_allow_html=True)
            b.markdown(" ".join(f'<span class="cb-pill" style="color:{STATUS[s][2]};background:{STATUS[s][3]}">'
                                f'{rep.count(s)} {STATUS[s][0]}</span>' for s in STATUS_ORDER if rep.count(s)),
                       unsafe_allow_html=True)
            if c.button("Open", key=f"open_{rep.id}", width="stretch"):
                st.session_state["report_id"] = rep.id
                st.switch_page(PAGE_RESULTS)
            d.download_button("Download", report.to_markdown(rep), file_name=f"creditbridge_{rep.id}.md",
                              mime="text/markdown", key=f"dl_{rep.id}", width="stretch",
                              icon=":material/download:")
    if len(saved) > 8:
        st.caption(f"Showing the 8 most recent of {len(saved)} reports. Open Results to see any of them.")

    st.write("")
    st.subheader("How it works")
    steps = [("1 · Choose schools", "Where you are now and where you want to go."),
             ("2 · Upload transcript", "An unofficial transcript PDF. The LLM reads every course."),
             ("3 · Review courses", "Check what was read and fix or drop anything before analysis."),
             ("4 · Get your report", "Match, Partial, None or Advisor Review for every course, with evidence.")]
    for col, (head, body) in zip(st.columns(4), steps):
        col.markdown(f'<div class="cb-card"><div class="l">{head}</div><div class="s">{body}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.caption(report.DISCLAIMER)


WIZ_STEPS = ["Choose schools", "Upload transcript", "Review courses", "Run analysis"]


def stepper(current: int) -> None:
    cells = []
    for i, name in enumerate(WIZ_STEPS, 1):
        cls = "on" if i == current else "done" if i < current else ""
        cells.append(f'<div class="cb-step {cls}"><b>{"✓" if i < current else i}</b>{name}</div>')
    st.markdown(f'<div class="cb-steps">{"".join(cells)}</div>', unsafe_allow_html=True)


def page_evaluate():
    st.markdown('<div class="cb-kicker">New evaluation</div>', unsafe_allow_html=True)
    st.title("Start evaluation")
    schools = catalog_ingest.source_first(catalog_ingest.list_schools())
    if len(schools) < 2:
        st.warning("CreditBridge needs at least two school catalogs (a source and a target). "
                   "Add them under Pipeline lab → Catalogs.")
        return
    wiz = st.session_state.setdefault("wiz", {"step": 1})
    stepper(wiz["step"])

    # ---- step 1: schools
    if wiz["step"] == 1:
        st.subheader("Where are you transferring from and to?")
        c1, c2 = st.columns(2)
        last_src, last_tgt = last_schools()
        src_default = next((x for x in (wiz.get("source"), last_src) if x in schools), default_source(schools))
        src = c1.selectbox("Your current school (source)", schools, index=schools.index(src_default))
        targets = target_choices(schools, src)
        tgt_default = next((x for x in (wiz.get("target"), last_tgt) if x in targets), targets[0])
        tgt = c2.selectbox("School you want to transfer to (target)", targets, index=targets.index(tgt_default))
        for col, school in ((c1, src), (c2, tgt)):
            courses = catalog_ingest.load(school)
            year = catalog_years(courses)
            col.markdown(f'<span class="cb-note">{len(courses)} courses in the catalog'
                         f'{" · " + esc(year) if year else ""} · '
                         f'{esc(SCHOOL_TYPES.get(courses[0].school_type, ""))}</span>', unsafe_allow_html=True)
        st.caption("Only courses in these catalogs can be matched. A course from a subject that has not been "
                   "loaded is sent to Advisor Review.")
        if st.button("Continue", type="primary", icon=":material/arrow_forward:"):
            wiz.update(step=2, source=src, target=tgt)
            st.rerun()

    # ---- step 2: upload
    elif wiz["step"] == 2:
        st.subheader("Upload your transcript")
        st.markdown(f'<span class="cb-note">{esc(wiz["source"])} → {esc(wiz["target"])}</span>',
                    unsafe_allow_html=True)
        samples = sorted(p.name for p in config.TRANSCRIPT_DIR.glob("*.pdf"))
        c1, c2 = st.columns(2)
        upload = c1.file_uploader("Transcript PDF", type=["pdf"], key="wiz_upload",
                                  help="An unofficial transcript with selectable text. Scanned images cannot be read.")
        pick = c2.selectbox("…or try a sample (synthetic) transcript", ["—"] + samples, key="wiz_pick")
        st.caption("Privacy: the transcript text is sent to the LLM API to be read. This project is built and "
                   "tested with synthetic transcripts.")
        b1, b2, _ = st.columns([1, 1.6, 4])
        if b1.button("Back", icon=":material/arrow_back:"):
            wiz["step"] = 1
            st.rerun()
        if b2.button("Read my transcript", type="primary", icon=":material/description:"):
            if upload:
                text, name = read_text(upload.getvalue(), upload.name), upload.name
            elif pick != "—":
                text, name = read_text(config.TRANSCRIPT_DIR / pick), pick
            else:
                st.error("Choose a transcript PDF or a sample first.")
                st.stop()
            t0 = time.perf_counter()
            try:
                with st.spinner("Reading your transcript…"):
                    tr, stats = transcript.extract(text)
            except (LLMError, ValueError) as e:
                st.error(str(e))
                st.stop()
            if not tr.courses:
                st.error("No courses were found in that file. Check that it is a transcript with selectable text.")
                st.stop()
            wiz.update(step=3, transcript=tr, filename=name, extract_cost=stats.cost_usd,
                       extract_seconds=time.perf_counter() - t0)
            st.rerun()

    # ---- step 3: review
    elif wiz["step"] == 3:
        tr: Transcript = wiz["transcript"]
        st.subheader("Review the courses we read")
        st.markdown(f'<span class="cb-note">{esc(wiz["filename"])} · {esc(tr.student_name or "name not found")} · '
                    f'{esc(tr.school or "school not printed")}</span>', unsafe_allow_html=True)
        if tr.school and wiz["source"].lower() not in tr.school.lower() and tr.school.lower() not in wiz["source"].lower():
            st.warning(f'The transcript says "{tr.school}" but you chose {wiz["source"]} as your school. '
                       "Go back if that is not right.")
        catalog = catalog_ingest.load(wiz["source"])
        df = pd.DataFrame([{"Include": True, "Code": c.code, "Title": c.title,
                            "Transfers to": transfer_label(catalog_ingest.find(catalog, c.code)),
                            "Units": c.units, "Grade": c.grade, "Term": c.term,
                            "In catalog": "Yes" if catalog_ingest.find(catalog, c.code) else "No"}
                           for c in tr.courses])
        st.caption("Fix anything that was read wrong, or untick a course to leave it out. "
                   "Courses not in the source catalog have no description to compare and go to Advisor Review.")
        edited = st.data_editor(
            df, hide_index=True, width="stretch", key="wiz_editor",
            column_config={"Include": st.column_config.CheckboxColumn(width="small"),
                           "Title": st.column_config.TextColumn(width="medium"),
                           "Units": st.column_config.NumberColumn(min_value=0, max_value=20, step=0.5, width="small"),
                           "Grade": st.column_config.TextColumn(width="small"),
                           "In catalog": st.column_config.TextColumn(disabled=True, width="small"),
                           "Transfers to": st.column_config.TextColumn(
                               disabled=True, width="small",
                               help="As printed in your school's catalog. A course not marked UC-transferable "
                                    "cannot earn UC credit.")})
        kept = edited[edited["Include"]]
        m = st.columns(3)
        m[0].metric("Courses to analyze", len(kept))
        m[1].metric("Units", f"{kept['Units'].fillna(0).sum():g}")
        m[2].metric("Not in source catalog", int((kept["In catalog"] == "No").sum()))
        b1, b2, _ = st.columns([1, 1.5, 4])
        if b1.button("Back", icon=":material/arrow_back:"):
            wiz["step"] = 2
            st.rerun()
        if b2.button("Run analysis", type="primary", disabled=kept.empty, icon=":material/analytics:"):
            try:
                courses = [TranscriptCourse(
                    code=str(r["Code"]).strip(), title=str(r["Title"]).strip(),
                    units=None if pd.isna(r["Units"]) else float(r["Units"]),
                    grade=None if pd.isna(r["Grade"]) or not str(r["Grade"]).strip() else str(r["Grade"]),
                    term=None if pd.isna(r["Term"]) or not str(r["Term"]).strip() else str(r["Term"]))
                    for _, r in kept.iterrows()]
            except ValueError as e:
                st.error(f"One of the rows is not valid: {str(e).splitlines()[-1].strip()}")
                st.stop()
            wiz.update(step=4, courses=courses)
            st.rerun()

    # ---- step 4: analysis
    else:
        tr: Transcript = wiz["transcript"]
        st.subheader("Analyzing your courses")
        st.markdown(f'<span class="cb-note">{esc(wiz["source"])} → {esc(wiz["target"])} · '
                    f'{len(wiz["courses"])} courses</span>', unsafe_allow_html=True)
        bar = st.progress(0.0, text="Starting…")
        with st.status("Running the pipeline", expanded=True) as status:
            st.write("✓ Transcript read and reviewed")
            st.write("Applying unit and level rules, then shortlisting 5 courses per course at "
                     f"{wiz['target']}…")
            try:
                rep = report.from_transcript(
                    Transcript(student_name=tr.student_name, school=tr.school, courses=wiz["courses"]),
                    source_school=wiz["source"], target_school=wiz["target"], embedder_kind=embedder_kind,
                    extract_cost_usd=wiz.get("extract_cost", 0.0), extract_calls=1,
                    progress=lambda i, n: bar.progress(i / n, text=f"Judged {i} of {n} courses…"))
            except (LLMError, ValueError) as e:
                status.update(label="Analysis failed", state="error")
                st.error(str(e))
                if st.button("Back to review"):
                    wiz["step"] = 3
                    st.rerun()
                st.stop()
            rep.seconds = round(rep.seconds + wiz.get("extract_seconds", 0.0), 1)
            st.write("✓ Every course code and quote verified against the catalogs")
            report.save(rep)
            status.update(label="Analysis complete", state="complete")
        bar.empty()
        st.session_state["report_id"] = rep.id
        st.session_state.pop("wiz", None)
        st.switch_page(PAGE_RESULTS)


@st.dialog("Course detail", width="large")
def course_detail(rep: report.TransferReport, r: report.ReportRow) -> None:
    st.markdown(f"{pill(r.status)}", unsafe_allow_html=True)
    st.caption(STATUS_HELP[r.status])
    if r.advisor_reason:
        st.warning(f"Why this needs an advisor: {r.advisor_reason}")
    if r.reasoning and r.reasoning != r.advisor_reason:
        st.markdown("**Why**")
        st.write(r.reasoning)
    shown = r.status in ("match", "partial") or (r.status == "advisor" and r.target_code)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{esc(r.code)} · {esc(r.title)}**<br><span class='cb-note'>{esc(rep.source_school)} · "
                    f"{f'{r.units:g} units' if r.units is not None else 'units unknown'}"
                    f"{' · grade ' + esc(r.grade) if r.grade else ''}</span>", unsafe_allow_html=True)
        if r.source_evidence:
            st.markdown(f'<div class="cb-quote">“{esc(r.source_evidence)}”</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="cb-desc">{highlight(r.source_description, r.source_evidence)}</div>',
                    unsafe_allow_html=True)
    with right:
        if shown:
            closest = " (closest course considered)" if r.status == "advisor" else ""
            st.markdown(f"**{esc(r.target_code)} · {esc(r.target_title)}**{closest}<br><span class='cb-note'>"
                        f"{esc(rep.target_school)} · "
                        f"{f'{r.target_units:g} units' if r.target_units is not None else 'units unknown'}</span>",
                        unsafe_allow_html=True)
            if r.target_evidence:
                st.markdown(f'<div class="cb-quote">“{esc(r.target_evidence)}”</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="cb-desc">{highlight(r.target_description, r.target_evidence)}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f"**No equivalent at {esc(rep.target_school)}**", unsafe_allow_html=True)
            why = ("None of the shortlisted courses covers substantially the same content at the same level."
                   if r.considered else "No course was compared, for the reason given above.")
            st.markdown(f'<div class="cb-desc"><span class="cb-note">{why}</span></div>', unsafe_allow_html=True)
    if r.considered:
        st.markdown("**Courses compared**")
        st.caption(" · ".join(r.considered))
    foot = [f"Confidence {r.confidence:.0%}" if r.confidence else None,
            "Evidence quotes are highlighted where they appear in the catalog text.",
            "Served from the pair cache." if r.cached else None]
    st.caption(" · ".join(f for f in foot if f))


def page_results():
    st.markdown('<div class="cb-kicker">Transfer report</div>', unsafe_allow_html=True)
    saved = report.list_saved()
    if not saved:
        st.title("Results")
        st.info("No reports yet.")
        if st.button("Start evaluation", type="primary"):
            st.switch_page(PAGE_EVALUATE)
        return
    ids = [r.id for r in saved]
    current = st.session_state.get("report_id")
    chosen = st.selectbox("Report", ids, index=ids.index(current) if current in ids else 0,
                          format_func=lambda i: report_name(saved[ids.index(i)]), label_visibility="collapsed")
    st.session_state["report_id"] = chosen
    rep = saved[ids.index(chosen)]

    st.title(f"{rep.source_school} → {rep.target_school}")
    st.markdown(f'<span class="cb-note">{esc(rep.student_name or "Student")} · {when(rep.created)} · '
                f'{len(rep.rows)} courses · {rep.total_units:g} units</span>', unsafe_allow_html=True)

    st.markdown(cards(*(card(STATUS[s][0], rep.count(s), f"{rep.units(s):g} units", STATUS[s][2])
                        for s in STATUS_ORDER)), unsafe_allow_html=True)
    st.markdown(units_bar(rep), unsafe_allow_html=True)
    st.markdown(f'<span class="cb-note"><b>{rep.units("match"):g} of {rep.total_units:g} units</b> are likely to '
                f'transfer as an equivalent course.</span>', unsafe_allow_html=True)

    st.write("")
    f1, f2 = st.columns([3, 2], vertical_alignment="bottom")
    options = ["all"] + [s for s in STATUS_ORDER if rep.count(s)]
    show = f1.segmented_control(
        "Show", options, default="all", key=f"filter_{rep.id}",
        format_func=lambda s: f"All ({len(rep.rows)})" if s == "all" else f"{STATUS[s][0]} ({rep.count(s)})") or "all"
    query = f2.text_input("Search", placeholder="Search by course code or title", key=f"q_{rep.id}",
                          label_visibility="collapsed").strip().lower()

    rows = [(i, r) for i, r in enumerate(rep.rows)
            if (show == "all" or r.status == show)
            and (not query or query in f"{r.code} {r.title} {r.target_code or ''} {r.target_title or ''}".lower())]
    if not rows:
        st.info("No courses match that filter.")
    for i, r in rows:
        with st.container(border=True):
            main, side = st.columns([6, 1.2], vertical_alignment="center")
            if r.status in ("match", "partial"):
                target = (f'<span class="arrow">→</span><span class="code" style="min-width:0">'
                          f'{esc(r.target_code)}</span><span class="title">{esc(r.target_title)}</span>')
            elif r.status == "advisor":
                target = '<span class="muted">' + esc(r.advisor_reason or "Needs a human decision") + "</span>"
            else:
                target = '<span class="arrow">→</span><span class="muted">No equivalent found</span>'
            units = f"{r.units:g} units" if r.units is not None else "units unknown"
            conf = f" · {r.confidence:.0%} confidence" if r.confidence and r.status != "advisor" else ""
            main.markdown(
                f'<div class="cb-row">{pill(r.status)}<span class="code">{esc(r.code)}</span>'
                f'<span class="title">{esc(r.title)}</span></div><div class="cb-row to">{target}</div>'
                f'<div class="cb-note" style="margin-top:6px">{units}'
                f'{" · grade " + esc(r.grade) if r.grade else ""}{" · " + esc(r.term) if r.term else ""}{conf}</div>',
                unsafe_allow_html=True)
            if side.button("Details", key=f"detail_{rep.id}_{i}", width="stretch"):
                course_detail(rep, r)

    st.write("")
    d1, d2, d3, _ = st.columns([1.6, 1.4, 1.5, 3])
    d1.download_button("Download report", report.to_markdown(rep), file_name=f"creditbridge_{rep.id}.md",
                       mime="text/markdown", type="primary", icon=":material/download:", width="stretch")
    d2.download_button("Download data", rep.model_dump_json(indent=2), file_name=f"creditbridge_{rep.id}.json",
                       mime="application/json", icon=":material/data_object:", width="stretch")
    if d3.button("New evaluation", icon=":material/add:", width="stretch"):
        st.session_state.pop("wiz", None)
        st.switch_page(PAGE_EVALUATE)
    st.caption(f"Generated in {rep.seconds:.0f}s · {rep.llm_calls} LLM calls · {rep.cache_hits} served from cache · "
               f"{money(rep.cost_usd)} · {rep.model}")
    st.info(report.DISCLAIMER)
    with st.expander("Delete this report"):
        st.write("This removes the saved report from this computer. It cannot be undone.")
        if st.button("Delete report", key=f"del_{rep.id}"):
            report.delete(rep.id)
            st.session_state.pop("report_id", None)
            st.rerun()


# =========================================================================== pipeline lab pages
# --------------------------------------------------------------------------- 1. catalogs
def page_catalogs():
    st.subheader("Ingest a course catalog with the LLM")
    st.write("Paste-and-save the catalog web page as `.txt`, or use the catalog PDF. The LLM pulls out "
             "every course; code then checks that each description appears **word for word** in the source.")
    raw_files = sorted(p.name for p in config.RAW_DIR.glob("*") if p.suffix.lower() in {".txt", ".pdf"})
    c1, c2 = st.columns([1, 1])
    with c1:
        upload = st.file_uploader("Catalog file", type=["txt", "pdf"], key="cat_upload")
        picked = st.selectbox("…or a file from data/raw/", ["—"] + raw_files)
    with c2:
        school = st.text_input("School name", placeholder="e.g. UC Riverside")
        stype = st.selectbox("School type", list(SCHOOL_TYPES), format_func=SCHOOL_TYPES.get)
        year = st.text_input("Catalog year", placeholder="2025-2026")
        subjects = st.text_input("Keep subjects (optional)", placeholder="CS MATH")

    if st.button("Extract courses", type="primary", disabled=not school):
        if upload:
            text, src = read_text(upload.getvalue(), upload.name), upload.name
        elif picked != "—":
            text, src = read_text(config.RAW_DIR / picked), picked
        else:
            st.error("Choose a catalog file first.")
            st.stop()
        bar = st.progress(0.0, text="Sending catalog text to the LLM…")
        try:
            rep = catalog_ingest.ingest(text, school=school, school_type=stype, catalog_year=year or None,
                                        source=src, subjects=subjects.split() or None,
                                        progress=lambda i, n: bar.progress(i / n, text=f"Chunk {i} of {n}…"))
        except LLMError as e:
            st.error(str(e))
            st.stop()
        bar.empty()
        catalog_ingest.save(rep.courses, school)
        with st.spinner("Building vector index…"):
            index.build(school, embedder_kind)
        m = st.columns(5)
        m[0].metric("Courses saved", rep.kept)
        m[1].metric("Not word-for-word", rep.not_verbatim)
        m[2].metric("Other subjects skipped", rep.filtered_subject)
        m[3].metric("LLM cost", money(rep.cost_usd))
        m[4].metric("Time", f"{rep.latency_ms / 1000:.1f}s")
        st.success(f"Saved {rep.kept} {school} courses and built the vector index.")

    st.divider()
    st.subheader("Saved catalogs")
    schools = catalog_ingest.list_schools()
    if not schools:
        st.info("No catalogs yet. Ingest a source school (e.g. Riverside City College) and a target school.")
    for s in schools:
        courses = catalog_ingest.load(s)
        flagged = sum(not c.verbatim_ok for c in courses)
        built = index.is_built(s, embedder_kind)
        with st.expander(f"**{s}** · {len(courses)} courses · "
                         f"{'index ready' if built else 'not indexed'}"
                         f"{f' · {flagged} flagged' if flagged else ''}"):
            df = pd.DataFrame([{"Code": c.code, "Title": c.title, "Units": c.units, "Level": c.level,
                                "Verbatim": "✅" if c.verbatim_ok else "⚠️",
                                **({"Transfers to": catalog_ingest.describe_transfer(c.transfers_to)}
                                   if c.school_type == "community_college" else {}),
                                "Description": c.description}
                               for c in courses])
            st.dataframe(df, hide_index=True, width="stretch")
            if st.button(f"Rebuild index for {s}", key=f"idx_{s}"):
                n = index.build(s, embedder_kind)
                st.success(f"Indexed {n} courses.")

# --------------------------------------------------------------------------- 2. transcript
def page_transcript():
    st.subheader("Read a transcript with the LLM")
    st.write("Upload a transcript PDF. The LLM returns structured JSON; Pydantic validates every field "
             "(units 0–20, real letter grades) and the call is retried once if validation fails.")
    t_files = sorted(p.name for p in config.TRANSCRIPT_DIR.glob("*.pdf"))
    c1, c2 = st.columns([1, 1])
    with c1:
        t_upload = st.file_uploader("Transcript PDF", type=["pdf"], key="tr_upload")
    with c2:
        t_pick = st.selectbox("…or a synthetic transcript from data/transcripts/", ["—"] + t_files)
    if st.button("Extract transcript", type="primary"):
        if t_upload:
            text = read_text(t_upload.getvalue(), t_upload.name)
        elif t_pick != "—":
            text = read_text(config.TRANSCRIPT_DIR / t_pick)
        else:
            st.error("Choose a transcript first.")
            st.stop()
        try:
            with st.spinner("Calling the LLM…"):
                tr, stats = transcript.extract(text)
        except (LLMError, ValueError) as e:
            st.error(str(e))
            st.stop()
        st.session_state["transcript"] = tr
        st.session_state["tr_stats"] = stats

    if "transcript" in st.session_state:
        tr, stats = st.session_state["transcript"], st.session_state["tr_stats"]
        m = st.columns(5)
        m[0].metric("Courses", len(tr.courses))
        m[1].metric("Attempts", stats.attempts)
        m[2].metric("Tokens in / out", f"{stats.input_tokens:,} / {stats.output_tokens:,}")
        m[3].metric("Cost", money(stats.cost_usd))
        m[4].metric("Latency", f"{stats.latency_ms / 1000:.1f}s")
        st.write(f"**Student:** {tr.student_name or '—'}  ·  **School:** {tr.school or '—'}")
        st.dataframe(pd.DataFrame([c.model_dump() for c in tr.courses]), hide_index=True,
                     width="stretch")
        with st.expander("Validated JSON"):
            st.code(json.dumps(tr.model_dump(), indent=2), language="json")

# --------------------------------------------------------------------------- 3. baseline match
def page_match():
    st.subheader("Match: retrieve candidates, then let the LLM judge decide")
    st.write("**Step 1, baseline.** For each course, CreditBridge looks up its full description in the source "
             "catalog, embeds it, and retrieves the 5 most similar courses at the target school.  \n"
             "**Step 2, LLM judge.** The LLM reads the source course next to those 5 candidates and picks the "
             "equivalent one, or says none is. Code rejects any course that is not a candidate and checks "
             "that each quoted phrase appears word for word in the catalog.")
    schools = catalog_ingest.list_schools()
    if "transcript" not in st.session_state:
        st.info("Extract a transcript on the Transcript page first.")
    elif len(schools) < 2:
        st.info("Ingest at least two catalogs (a source and a target) on the Catalogs page.")
    else:
        tr = st.session_state["transcript"]
        schools = catalog_ingest.source_first(schools)
        guess = next((s for s in schools if tr.school and s.lower() in tr.school.lower()), default_source(schools))
        c1, c2 = st.columns(2)
        src = c1.selectbox("Source school (transcript)", schools, index=schools.index(guess))
        tgt = c2.selectbox("Target school", target_choices(schools, src))
        b1, b2 = st.columns(2)
        if b1.button("Find candidates (baseline)", type="primary"):
            if not index.is_built(tgt, embedder_kind):
                index.build(tgt, embedder_kind)
            st.session_state["matches"] = baseline.match_transcript(
                tr.courses, source_school=src, target_school=tgt, embedder_kind=embedder_kind)
            st.session_state.pop("judged", None)
        if b2.button("Run LLM judge", help="One LLM call per transcript course."):
            if not index.is_built(tgt, embedder_kind):
                index.build(tgt, embedder_kind)
            bar = st.progress(0.0, text="Judging…")
            try:
                st.session_state["judged"] = judge.judge_transcript(
                    tr.courses, source_school=src, target_school=tgt, embedder_kind=embedder_kind,
                    progress=lambda i, n: bar.progress(i / n, text=f"Judging course {i} of {n}…"))
                st.session_state["judged_target"] = tgt
            except LLMError as e:
                st.error(str(e))
            bar.empty()

        judged = st.session_state.get("judged", [])
        if judged:
            st.markdown(f"#### Judge verdicts → {st.session_state.get('judged_target', tgt)}")
            m = st.columns(4)
            m[0].metric("Match / partial", f"{sum(j.status == 'match' for j in judged)} / "
                                           f"{sum(j.status == 'partial' for j in judged)}")
            m[1].metric("No equivalent", sum(j.status == "none" for j in judged))
            m[2].metric("Ask an advisor", sum(j.status == "advisor" for j in judged),
                        help="Low confidence, a quote that failed the check, or no source description.")
            m[3].metric("LLM cost", money(sum(j.cost_usd for j in judged)))
            for j in judged:
                p = j.predicted
                head = f"{STATUS_ICON[j.status]} **{j.source_code}** {j.source_title}  →  "
                if j.status in ("match", "partial"):
                    head += f"**{p.code}** {p.title} ({j.status}, {j.confidence:.0%})"
                elif j.status == "advisor":
                    head += "ask an advisor"
                else:
                    head += f"no equivalent ({j.confidence:.0%})"
                with st.expander(head):
                    if j.advisor_reason:
                        st.warning(f"Sent to an advisor: {j.advisor_reason}")
                    st.write(j.reasoning)
                    if j.source_evidence:
                        st.markdown(f"> **{j.source_code}:** “{j.source_evidence}”")
                    if p and j.target_evidence:
                        st.markdown(f"> **{p.code}:** “{j.target_evidence}”")
                    if j.judged:
                        base = j.candidates[0].code if j.candidates else "—"
                        st.caption(f"Baseline top-1: {base} · judge ranking: {', '.join(j.ranking)} · "
                                   + ("cached" if j.cached else f"{money(j.cost_usd)} · {j.latency_ms / 1000:.1f}s"))
            st.caption("A prediction from catalog text, not an official articulation decision. "
                       "Confirm with ASSIST.org or a counselor.")
            st.markdown("#### Baseline candidates")
        for mr in st.session_state.get("matches", []):
            top = mr.top1
            head = f"**{mr.source_code}** {mr.source_title}  →  " + (
                f"**{top.code}** {top.title} ({top.similarity:.2f})" if top else "no candidates")
            with st.expander(head):
                if not mr.source_found_in_catalog:
                    st.warning("Not found in the source catalog; matched on the title only.")
                for rank, c in enumerate(mr.candidates, 1):
                    cols = st.columns([1, 4, 2])
                    cols[0].markdown(f"**#{rank}**  \n`{c.code}`")
                    cols[1].markdown(f"**{c.title}** · {c.units or '?'} units · {c.level}  \n"
                                     f"<small>{c.description[:220]}…</small>", unsafe_allow_html=True)
                    cols[2].progress(min(c.similarity, 1.0), text=f"similarity {c.similarity:.2f}")

# --------------------------------------------------------------------------- 4. evaluation
def page_accuracy():
    st.subheader("Evaluate the baseline and the judge against official agreements")
    st.write("Ground truth = course pairs copied from ASSIST.org. Only rows marked `verified=yes` are scored, "
             "unless you include unverified rows for a provisional number. Tune thresholds on the 30% split and "
             "report on the held-out 70%.")
    gt_files = sorted(p.name for p in config.GROUND_TRUTH_DIR.glob("*.csv"))
    schools = catalog_ingest.source_first(catalog_ingest.list_schools())
    if not gt_files or len(schools) < 2:
        st.info("Add a ground-truth CSV to data/ground_truth/ and ingest two catalogs.")
    else:
        c1, c2, c3 = st.columns(3)
        gt = c1.selectbox("Ground truth", gt_files)
        g_src, g_tgt = evaluate.guess_schools(config.GROUND_TRUTH_DIR / gt, schools)   # the file's own schools
        esrc = c2.selectbox("Source", schools, key=f"esrc_{gt}",
                            index=schools.index(g_src if g_src in schools else default_source(schools)))
        e_targets = target_choices(schools, esrc)
        etgt = c3.selectbox("Target", e_targets, key=f"etgt_{gt}",
                            index=e_targets.index(g_tgt) if g_tgt in e_targets else 0)
        method = st.radio("Matcher", ["baseline", "judge"], horizontal=True,
                          format_func=lambda k: "Embeddings baseline" if k == "baseline"
                          else "LLM judge (one LLM call per row)")
        thr = st.slider("Baseline: say “no equivalent” when top similarity is below", 0.0, 1.0, 0.0, 0.05,
                        disabled=method == "judge")
        e1, e2 = st.columns(2)
        split = e1.selectbox("Rows", ["all", "tune", "report"], format_func={
            "all": "All rows", "tune": "Tune split (30%)", "report": "Held-out report split (70%)"}.get)
        unverified = e2.checkbox("Include unverified rows (provisional)")
        if st.button("Run evaluation", type="primary"):
            if not index.is_built(etgt, embedder_kind):
                index.build(etgt, embedder_kind)
            try:
                with st.spinner("Scoring…"):
                    rep = evaluate.run(config.GROUND_TRUTH_DIR / gt, source_school=esrc, target_school=etgt,
                                       threshold=thr, embedder_kind=embedder_kind, method=method,
                                       include_unverified=unverified, split=split)
            except LLMError as e:
                st.error(str(e))
                st.stop()
            if not rep.pairs:
                st.warning(f"Nothing to score ({rep.skipped_unverified} unverified rows, "
                           f"{rep.skipped_no_source} courses not in the source catalog). "
                           "Check pairs on ASSIST.org and set verified=yes.")
            else:
                m = st.columns(4)
                m[0].metric("Top-1 accuracy", f"{rep.top1_accuracy:.0%}", help=f"{rep.n_equivalent} pairs")
                m[1].metric("Top-3 accuracy", f"{rep.top3_accuracy:.0%}")
                m[2].metric("“No equivalent” caught", f"{rep.none_detection:.0%}", help=f"{rep.n_none} pairs")
                m[3].metric("Courses scored", len(rep.pairs), help=f"{rep.skipped_unverified} unverified skipped")
                st.caption(f"Not scored: {rep.skipped_no_source} courses that are not in the source catalog yet · "
                           f"{rep.combo_rows} combination rows (a course that only counts together with another). "
                           "A course with several accepted answers counts as correct for any of them.")
                m2 = st.columns(4)
                m2[0].metric("Overall accuracy", f"{rep.overall_accuracy:.0%}")
                m2[1].metric("Confidently wrong", f"{rep.confidently_wrong:.0%}",
                             help="Wrong answers that were NOT sent to an advisor. Target: under 10%.")
                m2[2].metric("Sent to advisor", f"{rep.advisor_rate:.0%}")
                if method == "judge":
                    m2[3].metric("Judge cost", money(rep.cost_usd), help=f"{rep.latency_ms / 1000:.1f}s of LLM time")
                if any(not p.verified for p in rep.pairs):
                    st.warning(f"Provisional: {sum(not p.verified for p in rep.pairs)} of {len(rep.pairs)} rows "
                               "are not hand-verified against ASSIST yet.")
                st.dataframe(pd.DataFrame([{
                    "": "✅" if p.hit_top1 else "❌", "Source": p.source_code, "Expected": p.expected,
                    "Predicted": p.predicted, "Similarity": round(p.top1_similarity, 2),
                    "Top 3": ", ".join(p.top_codes[:3]),
                    "In source catalog": "yes" if p.source_found else "no",
                    **({"Status": p.status, "Judge reasoning": p.reasoning} if method == "judge" else {}),
                    "Verified": "yes" if p.verified else "no"} for p in rep.pairs]),
                    hide_index=True, width="stretch")

# --------------------------------------------------------------------------- 5. cost
def page_cost():
    st.subheader("Every LLM call, logged")
    calls = usage_log.all_calls()
    if not calls:
        st.info("No LLM calls yet.")
    else:
        df = pd.DataFrame(calls)
        m = st.columns(4)
        m[0].metric("Calls", len(df))
        m[1].metric("Total cost", money(df["cost_usd"].sum()))
        m[2].metric("Tokens in / out", f"{df['input_tokens'].sum():,} / {df['output_tokens'].sum():,}")
        m[3].metric("Median latency", f"{df['latency_ms'].median() / 1000:.1f}s")
        df["time"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%b %d %H:%M:%S")
        st.dataframe(df[["time", "operation", "model", "input_tokens", "output_tokens", "cost_usd",
                         "latency_ms", "attempts", "ok"]], hide_index=True, width="stretch")
        hits = df[df["note"].fillna("").str.startswith("cache hit")]
        if len(hits):
            saved = hits["note"].str.extract(r"saved \$([0-9.]+)")[0].astype(float).sum()
            st.caption(f"Pair cache: {len(hits)} judge calls answered from cache, about {money(saved)} not spent. "
                       f"{cache.size()} verdicts stored.")
        if df["cost_usd"].sum() > 0:
            st.caption("Cost by operation (USD)")
            st.bar_chart(df.groupby("operation")["cost_usd"].sum(), color="#1B7F79")


# =========================================================================== navigation
PAGE_DASHBOARD = st.Page(page_dashboard, title="Dashboard", icon=":material/home:", url_path="dashboard", default=True)
PAGE_EVALUATE = st.Page(page_evaluate, title="Start evaluation", icon=":material/play_circle:", url_path="evaluate")
PAGE_RESULTS = st.Page(page_results, title="Results", icon=":material/fact_check:", url_path="results")

st.navigation({
    "Student": [PAGE_DASHBOARD, PAGE_EVALUATE, PAGE_RESULTS],
    "Pipeline lab": [
        st.Page(page_catalogs, title="Catalogs", icon=":material/menu_book:", url_path="catalogs"),
        st.Page(page_transcript, title="Transcript", icon=":material/description:", url_path="transcript"),
        st.Page(page_match, title="Match", icon=":material/compare_arrows:", url_path="match"),
        st.Page(page_accuracy, title="Accuracy", icon=":material/target:", url_path="accuracy"),
        st.Page(page_cost, title="Cost & latency", icon=":material/payments:", url_path="cost"),
    ],
}).run()
