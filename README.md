# CreditBridge

Predicts which of a student's courses will transfer to another school, using the Claude API
and public course catalogs, and says "ask an advisor" instead of guessing when it is not sure.
Every prediction quotes both catalogs as evidence, and every course code and quote is checked
in code.

Current data: **Riverside City College (56 courses) → UC Riverside (142 CS and MATH courses) and
CSU San Bernardino (43 lower-division CSE and MATH courses)**, scored against **86 official
ASSIST.org articulation rows** (74 RCC courses).

```
OFFLINE  raw catalog text ──LLM──▶ course records ──verbatim check──▶ data/catalogs/*.json ──embed──▶ ChromaDB
                          └──code──▶ UC/CSU transferability markers (community colleges)

ONLINE   transcript PDF
           1 Extract   LLM ──▶ validated course JSON (student reviews and edits it in the app)
           2 Filter    unit, level and UC/CSU-transferability rules
           3 Retrieve  embeddings ──▶ top 5 courses at the target school
           4 Judge     LLM ──▶ equivalent / partial / none + confidence + quoted evidence   (cached)
           5 Verify    real candidate? quotes word for word? confident enough? sequence course?
           6 Sequence  flagged sequence courses judged together as a block against the whole
                       target sequence (shown as the closest fit; still advisor review by default)
           Report      Match · Partial · None · Advisor Review  ──▶ saved, downloadable

EVAL     baseline and judge vs. ASSIST · combination rows scored at block level
         every LLM call ──▶ usage.sqlite (tokens · $ · ms)
```

## Project status (December 2026)

| Proposal target | Result | Status |
|---|---|---|
| LLM judge beats the embeddings baseline | 73% vs 44% on 52 held-out courses, +29 points, p = 0.0003 | Met |
| Under 10% confidently wrong | 2% held-out · 8% over all 74 courses | Met |
| Under 60 s from upload to report | 20 of 20 transcripts · median 8.3 s (3.3 s warm) | Met |
| Cost per run, before vs. after caching | $0.037 → $0.007 per transcript | Met |
| 20 synthetic transcripts | 20 transcripts · 130 courses · extraction 130/130 exact | Met |
| 150 ASSIST-labeled pairs | 86 rows · 74 courses | Partly |
| CBU catalog + 20 spot-checks | Not started | Not yet |

- **Weeks 1–2:** catalogs ingested and checked word for word, transcript extraction, embeddings
  baseline, rules, LLM judge with verification and advisor routing, sequence blocks, 86 ASSIST
  rows (UCR and CSUSB), held-out comparison (section 5).
- **Week 3:** the app end to end, the 20-transcript benchmark with verdict caching and cost logs
  (section 6), and hardening for live use: plain API error messages, timeouts and retries,
  per-course failure isolation, remembered schools, background model warm-up (see Notes).
- **Next:** final presentation (Dec 7), final report with error analysis (Dec 14).

## 1. Set up

```bash
cd creditbridge
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # Mac/Linux: cp .env.example .env
```

Open `.env` and paste your Claude API key after `ANTHROPIC_API_KEY=`. Then check the wiring
(no API key or internet needed; tests use a mock LLM and fictional schools):

```bash
pytest -q          # expect: 99 passed
```

## 2. Data

The catalogs and ground truth in `data/` are committed, so the app and evaluation run without
re-ingesting anything. The vector index is rebuilt locally on first use (the first run downloads
the bge-small embedding model, about 70 MB).

| File | What it is |
|---|---|
| `data/raw/ucr_cs_math.txt` | UCR CS and MATH course descriptions numbered below 200, from the UCR General Catalog 2026-2027 PDF |
| `data/raw/rcc_cis_mat.txt` | RCC's 18 CSC courses, from the 2025-2026 catalog |
| `data/raw/rcc_math_2026.txt` | RCC's 33 MATH courses plus CIS-1A and CIS-30A, from RCC's 2026-2027 course descriptions page (https://rcc.edu/academics/courses/) |
| `data/raw/rcc_stat_2026.txt` | RCC's 3 STAT courses, from the same page |
| `data/raw/csusb_cse_math.txt` | CSUSB's lower-division (1000-2999) CSE and MATH courses, from https://catalog.csusb.edu (current catalog, copied 2026-11-29) |
| `data/catalogs/*.json` | Extracted course records (one file per school) |
| `data/ground_truth/rcc_to_ucr.csv` | 40 ASSIST rows (RCC → UCR) with provenance; see `data/ground_truth/README.md` |
| `data/ground_truth/rcc_to_csusb.csv` | 46 ASSIST rows (RCC → CSUSB) with provenance |
| `data/transcripts/synthetic_01.pdf` | A synthetic transcript (no real student data) |
| `data/transcripts/bench/` | 20 synthetic benchmark transcripts and `manifest.json`, the answer key of what each prints |
| `data/benchmarks/benchmark_results.md` | The latest end-to-end benchmark (time, cost, caching, extraction) |

To rebuild the catalogs (about $0.80 of LLM calls in total):

```bash
python scripts/ingest_catalog.py data/raw/ucr_cs_math.txt --school "UC Riverside" --type uc --year 2026-2027 --subjects CS MATH
python scripts/ingest_catalog.py data/raw/rcc_cis_mat.txt --school "Riverside City College" --type community_college --year 2025-2026
python scripts/ingest_catalog.py data/raw/rcc_math_2026.txt --school "Riverside City College" --type community_college --year 2026-2027 --merge
python scripts/ingest_catalog.py data/raw/rcc_stat_2026.txt --school "Riverside City College" --type community_college --year 2026-2027 --merge
python scripts/ingest_catalog.py data/raw/csusb_cse_math.txt --school "CSU San Bernardino" --type csu --year "current (2026-11-29)" --subjects CSE MATH
```

`--merge` adds only courses that are not already saved, so existing records, and the cached
verdicts keyed on their text, stay as they are.

**Transferability.** Community-college catalogs print where each course transfers ("UC, CSU",
"CSU"). Ingestion reads that line with code, not the LLM. A course not marked UC-transferable is
never matched to a UC course on its own (likewise for CSU). If a catalog prints no markers at
all, nothing is blocked. To add markers to a catalog ingested before this existed (no LLM call):

```bash
python scripts/import_transferability.py data/raw/rcc_cis_mat.txt --school "Riverside City College"
```

**Synthetic transcripts:**

```bash
python scripts/make_synthetic_transcript.py --school "Riverside City College" --codes "CSC-5" "CSC-17A" "CSC-17C" "CSC-11" "CSC-7" "CSC-62" --out data/transcripts/synthetic_02.pdf
```

Use the codes exactly as they appear on the app's Catalogs page.

## 3. Run the app

```bash
streamlit run app.py
```

**Student pages**

| Page | What it does |
|---|---|
| Dashboard | Saved transfer reports (open or download), headline numbers, Start evaluation |
| Start evaluation | Four steps: choose source and target school, upload a transcript, review and edit the extracted courses (with each course's UC/CSU transferability), run the analysis with progress |
| Results | Match / Partial / None / Advisor Review counts and units, filter and search, a detail view per course with both catalog descriptions and the quoted evidence highlighted, report download (Markdown or JSON) |

Reports are saved to `data/reports/` (not committed) so they can be reopened later.

**Pipeline lab**

| Page | What it shows |
|---|---|
| Catalogs | LLM extraction of catalog text, verbatim check, transferability, vector index |
| Transcript | LLM extraction of a transcript PDF into validated JSON |
| Match | Top-5 similar target courses for every transcript course, then the judge's verdict |
| Accuracy | Baseline or judge against the ASSIST ground truth, on all rows or the tune / held-out split |
| Cost & latency | Every LLM call: tokens, dollars, milliseconds, and what the cache saved |

Optional API (`POST /report` runs the whole pipeline): `uvicorn api:app --reload`, then open
http://127.0.0.1:8000/docs

## 4. How a course is decided

- **Filter rules** (`rules.py`): a lower-division course never matches an upper-division one; a
  course cannot stand in for one worth far more units (quarter units are converted to semester
  units); a community-college course not marked UC-transferable never matches a UC course.
- **LLM judge** (`judge.py`): reads the source course next to its top-5 candidates and answers
  equivalent, partial or none, with a confidence and a quoted phrase from each description. A code
  that is not a candidate is rejected and retried once. Verdicts are cached by exact prompt
  (`cache.py`), so judging the same course and candidates again costs nothing.
- **Advisor routing.** A course goes to Advisor Review when a quote is not found word for word,
  when confidence is below `CREDITBRIDGE_ADVISOR_CONFIDENCE` (default 0.6), when the course is not
  in the source catalog, or when it maps a lettered sequence course (CSC-17A/17B/17C) onto a
  lettered target sequence (CS 010A/010B/010C). Official agreements often grant credit for
  sequences as a block (ASSIST: UCR CS 10C needs CSC-17C *and* CSC-18A), which a judge comparing
  one course at a time cannot see.
- **Sequence-level matching** (`sequence.py`). Flagged sequence courses are grouped by the target
  sequence they point at and judged together in one LLM call against every course of that
  sequence. The target sequences come from the members' shortlists and from a search with the
  whole block's text. A target can be satisfied by one course, or by several together (AND), with
  alternatives (OR). Codes and quotes are verified in code. The transferability rule is not applied
  inside a block, because agreements do combine a CSU-only course with others (RCC MATH-36).
  `CREDITBRIDGE_SEQUENCE_MATCHING` controls the result: `advise` (default) shows the block verdict
  as the closest fit but keeps the course in Advisor Review; `decide` reports it as the result;
  `off` skips it.

**Sequence matching is not solved.** For RCC's C++/Java sequences, the block judge still maps
courses by content (CSC-17A → CS 010B) where ASSIST maps them one step lower (CSC-17A → CS 010A),
and it misses the CSC-17C + CSC-18A combination. In `decide` mode this raised confidently wrong
from 11% to 39% on the 18 CSC courses, so sequence courses stay in Advisor Review by default.

## 5. Evaluation: does the LLM judge beat the baseline?

```bash
python scripts/compare_matchers.py --split report   # tune on 30%, report on the held-out 70%
python scripts/compare_matchers.py                  # every verified course
```

Both matchers are scored on the same courses. Each accuracy has a Wilson 95% interval; the
difference has a paired bootstrap 95% interval; an exact McNemar test checks the courses where
only one matcher is right. "Confidently wrong" counts wrong answers that were **not** sent to an
advisor (the target is under 10%). With `--split report`, the baseline's "no equivalent" similarity
threshold and the judge's advisor threshold are chosen on the 30% tune split first (best baseline
accuracy; lowest advisor threshold with at most 10% confidently wrong) and then applied, unchanged,
to the held-out 70%.

**Held-out 70% (52 courses, 2026-11-29).** Tuned on the other 30%: baseline threshold 0.75,
advisor threshold 0.65.

| | Baseline | LLM judge |
|---|---|---|
| Accuracy | 44% [32%, 58%] | 73% [60%, 83%] |
| Top-1, courses with an equivalent | 42% | 71% |
| Top-3, courses with an equivalent | 81% | 87% |
| "No equivalent" detected | 48% | 76% |
| Confidently wrong | 56% [42%, 68%] | 2% [0%, 10%] |
| Sent to Advisor Review | 0% | 40% |

Judge − baseline accuracy: **+29 points, 95% CI [+15, +42]**; 16 courses only the judge got right,
1 only the baseline (exact McNemar p = 0.0003). Confidently wrong: 29 → 1 (p < 0.0001).

By school pair on the held-out split: RCC → UCR (21 courses) +14 points [0, +29], p = 0.25, not
significant on its own; RCC → CSUSB (31 courses) +39 points [+19, +58], p = 0.002.

**All 74 verified courses** (advisor threshold 0.6, no baseline threshold): judge 74% vs baseline
41%, +34 points [+22, +46], p < 0.0001; confidently wrong 8% vs 59%; 27% sent to an advisor.

How independent these numbers are: the advisor and sequence rules were designed while looking at
RCC → UCR results, so UCR is not a clean held-out test. RCC → CSUSB was added after all design
decisions and is the cleaner test.

`run_eval.py` scores one school pair in more detail (per-course table, block-level scoring of
combination rows, `--sequence-mode off|advise|decide`). Block-level on RCC → UCR (89 checks): 76%
accurate, 10% confidently wrong, 22% sent to an advisor. The judge reproduces 2 of the 4 required
AND combinations exactly (MATH-11 + MATH-36 and MATH-9 + MATH-36 → MATH 005A).

## 6. End-to-end benchmark: time and cost per transcript

```bash
python scripts/make_benchmark_set.py   # once: 20 transcripts in data/transcripts/bench/ + manifest.json
python scripts/benchmark.py            # cold run, then warm run (about $1.40 of LLM calls)
```

Each synthetic transcript holds 4-9 real RCC courses (seeded, so the set is reproducible); about a
third also hold one general-education course that is not in the catalog. Targets alternate UC
Riverside and CSU San Bernardino. Every transcript goes through the whole pipeline. The benchmark
uses its own verdict cache: the cold run starts empty, the warm run repeats the same transcripts
with the cache the cold run filled. `manifest.json` is the answer key for scoring the LLM's
transcript extraction.

**Results on 2026-11-29** (20 transcripts, 130 courses; full table in
`data/benchmarks/benchmark_results.md`):

| | Cold cache | Warm cache |
|---|---|---|
| Upload to report, median | 8.3 s | 3.3 s |
| 90th percentile / slowest | 13.6 s / 29.9 s | 4.0 s / 4.5 s |
| Under 60 s | 20 of 20 | 20 of 20 |
| Cost per transcript | $0.037 | $0.007 |
| LLM calls / cache hits | 72 / 30 | 20 / 82 |
| Errors | 0 | 0 |

The cold run already reuses 30 verdicts, because later transcripts repeat courses that earlier
ones judged. The warm run's remaining cost is the one transcript-extraction call per transcript,
which is not cached. Transcript extraction matched the answer key exactly: every printed course
was found (130 of 130, no extra courses), with units, grade and term all correct, and the source
school was detected on all 20 transcripts. Report outcomes over the 130 courses: 35 match, 69 no
equivalent, 26 advisor review.

## Known limitations

- **Articulation gaps.** In the ground truth, `NONE` means "not on the agreement", which is not
  the same as "different content". CSC-8 → UCR CS 009A and CIS-30A → CSUSB CSE 1100 are content
  matches that the agreements simply do not list; catalog text cannot predict that.
- **Sequence policy.** Agreements map RCC's C++/Java sequence one step lower than the content
  suggests (UCR: CSC-17A → CS 010A; CSUSB: only CSC-17A → CSE 2020). At UCR these courses go to
  Advisor Review. At CSUSB the sequence rule does not fire, because CSUSB numbers its sequences
  (CSE 2010/2020) instead of lettering them, so CSC-17C and CSC-18C → CSE 2020 are confidently wrong.
- **Retrieval misses** (correct course outside the top 5): CSC-18A and CSC-18B → CS 010B,
  MATH-9 → MATH 006A, MATH-C2220 → MATH 009C (UCR); MATH-25E → MATH 1104 (CSUSB).
- **Advisor rate.** 27-40% of courses go to an advisor. That is the cost of keeping confident errors low.
- **Sample size.** 74 courses from one community college; on the held-out split one course is about
  2 percentage points. The proposal's target was 150 labeled pairs; there are 86 rows.
- RCC's CSC courses come from the 2025-2026 catalog; its MATH and STAT courses and the agreements
  are 2026-2027. CSUSB's catalog pages do not print a year.
- `--subjects` matches the letters before the course number, so codes such as `MATH-C2210` read
  as subject `MATHC`; leave `--subjects` off for RCC Mathematics.

## Project layout

```
creditbridge/
  config.py           settings from .env (model, prices, rules, modes, paths)
  schemas.py          Pydantic models, course-code normalization, level rules
  llm.py              Claude API wrapper: forced tool call, validate, retry once, log cost
  catalog_ingest.py   chunk -> LLM extract -> verbatim check -> transferability -> dedupe -> save / merge
  embeddings.py       bge-small (fastembed) or TF-IDF
  index.py            ChromaDB build + search
  transcript.py       transcript PDF -> Transcript
  rules.py            unit, level, transferability rules; lettered-sequence detection
  baseline.py         embeddings-only top-k matcher over candidates that pass the rules
  judge.py            LLM judge: equivalent / partial / none, verify, advisor routing, cached calls
  sequence.py         block matching of flagged sequence courses against whole target sequences
  cache.py            SQLite cache of LLM verdicts, keyed by model + exact prompt
  report.py           transcript -> TransferReport -> Markdown; saved reports
  evaluate.py         per-course and block-level scoring vs. ground truth; paired significance tests
  benchmark.py        synthetic transcript plans and extraction scoring for the end-to-end benchmark
  usage_log.py        SQLite log of every LLM call
  mock.py             regex stand-ins for the LLM, used only by tests
app.py                Streamlit app: student pages + pipeline lab
api.py                FastAPI endpoints
scripts/              ingest_catalog, import_transferability, run_eval, compare_matchers, benchmark,
                      make_synthetic_transcript, make_benchmark_set
tests/                99 tests (mock LLM + fake Claude client), fictional fixture schools
data/raw/             catalog source text        data/catalogs/   extracted course records
data/ground_truth/    ASSIST rows + provenance   data/transcripts/ synthetic transcripts
```

Not committed (rebuilt or created locally): `.env`, `data/index/`, `data/usage.sqlite`,
`data/judge_cache.sqlite`, `data/reports/`.

## Notes

- `tests/fixtures` contains two **fictional** schools, used only for automated tests.
- Model and prices are set in `.env`. The defaults are Claude Sonnet 5.5 (`claude-sonnet-5-5`)
  at $2 input / $10 output per million tokens.
- Quarter-system schools are listed in `CREDITBRIDGE_QUARTER_SCHOOLS` (default: UC Riverside).
- API failures never crash the app. Each call waits at most `CREDITBRIDGE_API_TIMEOUT` seconds
  (default 60) and the SDK retries connection errors, rate limits and server errors
  `CREDITBRIDGE_API_RETRIES` times (default 2). A failure while reading a transcript shows a plain
  message; a failure while judging one course sends that course to Advisor Review and the rest of
  the report still finishes.
- The app loads the embedding model in the background when it starts, so the first analysis is not
  slowed by it. Open the app a minute before a demo.
- The frontend is Streamlit (the proposal's stated fallback), not React.
- No embedding-model download possible? Set `CREDITBRIDGE_EMBEDDER=tfidf`.
