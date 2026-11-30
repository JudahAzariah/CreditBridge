# CreditBridge

Predicts which of a student's courses will transfer to another school, using the Claude API
and public course catalogs, and says "ask an advisor" instead of guessing when it is not sure.
Every prediction quotes both catalogs as evidence, and every course code and quote is checked
in code.

Current data: **Riverside City College (53 courses) → UC Riverside (142 CS and MATH courses)**,
scored against **40 official ASSIST.org articulation rows**.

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
pytest -q          # expect: 82 passed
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
| `data/catalogs/*.json` | Extracted course records (one file per school) |
| `data/ground_truth/rcc_to_ucr.csv` | 40 ASSIST rows with provenance; see `data/ground_truth/README.md` |
| `data/transcripts/synthetic_01.pdf` | A synthetic transcript (no real student data) |

To rebuild the catalogs (about $0.65 of LLM calls in total):

```bash
python scripts/ingest_catalog.py data/raw/ucr_cs_math.txt --school "UC Riverside" --type uc --year 2026-2027 --subjects CS MATH
python scripts/ingest_catalog.py data/raw/rcc_cis_mat.txt --school "Riverside City College" --type community_college --year 2025-2026
python scripts/ingest_catalog.py data/raw/rcc_math_2026.txt --school "Riverside City College" --type community_college --year 2026-2027 --merge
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

## 5. Evaluation

```bash
python scripts/run_eval.py data/ground_truth/rcc_to_ucr.csv --source "Riverside City College" --target "UC Riverside" --method both
```

Options: `--split tune|report` (stable 30/70 split by course), `--sequence-mode off|advise|decide`,
`--include-unverified`. "Confidently wrong" counts wrong answers that were **not** sent to an
advisor; the target is under 10%.

**Results on 2026-11-29** (30 verified RCC courses scored one by one; 7 combination rows scored
as blocks; sequence mode `advise`):

| | Baseline (embeddings) | LLM judge |
|---|---|---|
| Top-1 accuracy (20 courses with an equivalent) | 50% | 65% |
| Top-3 accuracy | 75% | 90% |
| "No equivalent" detected (10 courses) | 70% | 80% |
| Overall accuracy | 57% | 70% |
| Confidently wrong | 43% | 3% (1 course) |
| Sent to Advisor Review | 0% | 37% (11 courses) |
| Accuracy on courses answered without an advisor | 57% | 95% |

Block-level (combination rows, 89 checks over 14 blocks): 76% accurate, 10% confidently wrong,
22% sent to an advisor; Mathematics 81% / 6% / 21%, Computer Science 69% / 17% / 25%. The judge
reproduces 2 of the 4 required AND combinations exactly (MATH-11 + MATH-36 and MATH-9 + MATH-36 →
MATH 005A), not CSC-17C + CSC-18A → CS 010C or MATH-C2210 + MATH-C2220 → MATH 009B.

The evaluation set is small: one course is about 3 percentage points.

## Known limitations

- **CSC-8 → CS 009A** is the one confidently wrong course. RCC's CSC-8 and CIS-30A are both
  introductory Python courses; ASSIST articulates only CIS-30A to UCR CS 9A. The judge gives both the
  same answer with near-identical reasoning (confidence 0.60 and 0.70), because the catalog text does
  not separate them. In the ground truth, `NONE` means "not on the agreement", which is not the
  same as "different content". The verdict has been left unchanged.
- **Sequence courses** (CSC-17A/B/C, CSC-18A/B/C) go to Advisor Review, and MATH-1C does too
  although its answer is right.
- **Retrieval misses** (correct course outside the top 5): CSC-18A and CSC-18B → CS 010B,
  MATH-9 → MATH 006A, MATH-C2220 → MATH 009C.
- The advisor rate (37%) is the main cost of keeping confident errors low.
- RCC's CSC courses come from the 2025-2026 catalog; its MATH courses and the agreements are 2026-2027.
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
  evaluate.py         per-course and block-level scoring vs. ground truth (baseline or judge)
  usage_log.py        SQLite log of every LLM call
  mock.py             regex stand-ins for the LLM, used only by tests
app.py                Streamlit app: student pages + pipeline lab
api.py                FastAPI endpoints
scripts/              ingest_catalog, import_transferability, run_eval, make_synthetic_transcript
tests/                82 tests (mock LLM + fake Claude client), fictional fixture schools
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
- The frontend is Streamlit (the proposal's stated fallback), not React.
- No embedding-model download possible? Set `CREDITBRIDGE_EMBEDDER=tfidf`.
