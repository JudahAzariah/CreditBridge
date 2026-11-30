# Ground truth: Riverside City College → UC Riverside

`rcc_to_ucr.csv` holds official articulation pairs transcribed from ASSIST.org. No row comes
from a CreditBridge prediction.

## Where the rows come from

| Agreement | Academic year | Page |
|---|---|---|
| RCC → UCR, Computer Science department | 2026-2027 | https://assist.org/transfer/results?year=77&institution=78&agreement=46&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F46%2FDepartment%2F3229 |
| RCC → UCR, Mathematics department | 2026-2027 | https://assist.org/transfer/results?year=77&institution=78&agreement=46&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F46%2FDepartment%2F8983 |

Both were read on 2026-11-16. ASSIST ids: academic year 2026-2027 = 77, Riverside City College = 78,
UC Riverside = 46. Each CSV row repeats its agreement, URL and retrieval date, and `assist_text`
records the line as ASSIST shows it.

## What is and is not accessible

- **Works:** the normal ASSIST web pages. Pick the two schools on assist.org, click *View
  Agreements*, switch to *Department*, and open a department. Every UCR course in that
  department is listed with the RCC course or courses that articulate to it, or "No Course
  Articulated".
- **Does not work:** calling ASSIST's `/api/...` endpoints directly. They answer 400 without the
  site's anti-forgery token, so the workflow uses the rendered pages only.
- **Not reached yet:** RCC's own catalog site, so RCC Mathematics courses are not ingested. Their
  ground-truth rows are in the file but cannot be scored until the courses are in the RCC catalog.

## How to read a row

| Column | Meaning |
|---|---|
| `source_code` | RCC course, written the way our RCC catalog writes it (ASSIST lists `CIS 5` "same as `CSC 5`") |
| `target_code` | UCR course, or `NONE` |
| `relation` | `single`: the RCC course alone articulates. `combo`: only together with `combo_with` |
| `verified` | `yes` = transcribed from the ASSIST page on the `retrieved` date |
| `assist_text` | The agreement line, with AND / OR kept as shown |
| `agreement`, `source_url`, `retrieved` | Provenance |

Rules the evaluator applies (`creditbridge/evaluate.py`):

- A course with several `single` rows has several correct answers, and any one counts. Example:
  `CSC-7` → `CS 011` or `MATH 011` (cross-listed).
- `combo` rows are not scored course by course, because no single course is the answer. Example:
  `CSC-17C` **and** `CSC-18A` → `CS 010C`. They are scored at block level (`evaluate.run_blocks`).
- `NONE` means the RCC course appears in neither department agreement. Those two agreements
  cover every course in our UCR target catalog (CS and MATH), so "no equivalent in the target
  catalog" is the right label. It does not rule out credit in some other UCR department.
- A course that is not in the ingested RCC catalog is skipped and counted, not scored as a miss.

## Current contents (40 rows, all scorable)

- 30 RCC courses are scored one by one: 18 CSC courses, 9 MATH courses, CIS-1A, CIS-30A and
  MATH-70A. 20 have a single-course equivalent, 10 are `NONE`.
- 7 `combo` rows (CSC-17C + CSC-18A → CS 010C; MATH-11 or MATH-9 + MATH-36 → MATH 005A;
  MATH-C2210 + MATH-C2220 → MATH 009B) are scored at block level by `evaluate.run_blocks`.
- RCC Mathematics, CIS-1A and CIS-30A were added on 2026-11-29 from RCC's 2026-2027 course
  descriptions page (https://rcc.edu/academics/courses/), saved as `data/raw/rcc_math_2026.txt`.
  Its codes (MATH-C2210, MATH-36, MATH-70A) match the ASSIST rows exactly.

## Things to know

- RCC's CSC courses come from the 2025-2026 catalog; its MATH, CIS-1A and CIS-30A courses and the
  agreements are 2026-2027.
- `NONE` means "not articulated", which is not the same as "not equivalent in content". CSC-8 is
  the clearest case: its description is as close to UCR CS 009A as the articulated CIS-30A's is, but
  only CIS-30A is on the agreement.
- The official answers do not always follow course content. ASSIST accepts `CSC-5`, `CSC-17A`
  **or** `CSC-17B` for `CS 010A`, and `CSC-17C`, `CSC-18A` **or** `CSC-18B` for `CS 010B`.
- Spot-check a few rows against the pages above before quoting accuracy numbers in the report.

## Adding more pairs

1. Open the agreement on assist.org as described above (any department, or another target school).
2. Add one row per RCC course and UCR course. Use `relation=combo` when ASSIST joins courses with AND.
3. Fill `agreement`, `source_url` and `retrieved`, and set `verified=yes` only for rows read off the page.
4. Score: `python scripts/run_eval.py data/ground_truth/rcc_to_ucr.csv --source "Riverside City College" --target "UC Riverside" --method both`
