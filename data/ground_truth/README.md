# Ground truth: Riverside City College → UC Riverside and CSU San Bernardino

Official articulation pairs transcribed from ASSIST.org. No row comes from a CreditBridge
prediction.

| File | Rows | Scored courses |
|---|---|---|
| `rcc_to_ucr.csv` | 40 (33 single, 7 combination) | 30 |
| `rcc_to_csusb.csv` | 46 (all single) | 44 |
| **Total** | **86** | **74** |

## Where the rows come from

| Agreement | Academic year | Read on | Page |
|---|---|---|---|
| RCC → UCR, Computer Science | 2026-2027 | 2026-11-16 | https://assist.org/transfer/results?year=77&institution=78&agreement=46&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F46%2FDepartment%2F3229 |
| RCC → UCR, Mathematics | 2026-2027 | 2026-11-16 | https://assist.org/transfer/results?year=77&institution=78&agreement=46&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F46%2FDepartment%2F8983 |
| RCC → CSUSB, Computer Science and Engineering | 2026-2027 | 2026-11-29 | https://assist.org/transfer/results?year=77&institution=78&agreement=85&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F85%2FDepartment%2F3277 |
| RCC → CSUSB, Mathematics | 2026-2027 | 2026-11-29 | https://assist.org/transfer/results?year=77&institution=78&agreement=85&agreementType=to&view=agreement&viewBy=dept&viewByKey=77%2F78%2Fto%2F85%2FDepartment%2F9015 |

ASSIST ids: academic year 2026-2027 = 77, Riverside City College = 78, UC Riverside = 46, CSU San
Bernardino = 85. Each CSV row repeats its agreement, URL and retrieval date, and `assist_text`
records the line as ASSIST shows it.

## What is and is not accessible

- **Works:** the normal ASSIST web pages. Pick the two schools on assist.org, click *View
  Agreements*, switch to *Department*, and open a department. Every target course in that
  department is listed with the RCC course or courses that articulate to it. UCR writes "No Course
  Articulated", CSUSB writes "No Comparable Course" or "This Course is Never Articulated".
- **Does not work:** calling ASSIST's `/api/...` endpoints directly (they answer 400 without the
  site's anti-forgery token), so the workflow uses the rendered pages only.

## How to read a row

| Column | Meaning |
|---|---|
| `source_code` | RCC course, written the way our RCC catalog writes it (ASSIST lists `CIS 5` "same as `CSC 5`") |
| `target_code` | Target course, or `NONE` |
| `relation` | `single`: the RCC course alone articulates. `combo`: only together with `combo_with` |
| `verified` | `yes` = transcribed from the ASSIST page on the `retrieved` date |
| `assist_text` | The agreement line, with AND / OR kept as shown |
| `agreement`, `source_url`, `retrieved` | Provenance |

Rules the evaluator applies (`creditbridge/evaluate.py`):

- A course with several `single` rows has several correct answers, and any one counts. Examples:
  `CSC-7` → `CS 011` or `MATH 011` (cross-listed at UCR); `MATH-70A` → `CSE 1300` or `CSE 1300L`
  (CSUSB lists the two together as satisfied by MATH 70A).
- `combo` rows are not scored course by course, because no single course is the answer. Example:
  `CSC-17C` **and** `CSC-18A` → `CS 010C`. They are scored at block level (`evaluate.run_blocks`).
- A course that is not in the ingested RCC catalog is skipped and counted, not scored as a miss.
- The 30% tune / 70% report split is made per file: courses are ordered by a stable hash of their
  code and exactly the first 30% are the tune set.

What `NONE` means:

- **UCR:** the RCC CSC course appears in neither department agreement. Those agreements cover
  every course in our UCR target catalog.
- **CSUSB:** an RCC course that RCC's own catalog marks CSU-transferable appears in neither
  department agreement. Courses RCC marks non-transferable get no row, because no CSU
  articulation is possible for them and they would only be trivially correct.
- In both, `NONE` means "not articulated", which is not the same as "not equivalent in content".
  CSC-8 is the clearest case: its description is as close to UCR CS 009A as the articulated
  CIS-30A's is, but only CIS-30A is on the agreement.

## Sources of the RCC and target catalogs

- RCC CSC courses: 2025-2026 catalog (`data/raw/rcc_cis_mat.txt`).
- RCC MATH, CIS-1A, CIS-30A and STAT courses: RCC's 2026-2027 course descriptions page
  (https://rcc.edu/academics/courses/), saved as `data/raw/rcc_math_2026.txt` and
  `data/raw/rcc_stat_2026.txt`. Their codes (MATH-C2210, MATH-70A, STAT-C1000) match ASSIST exactly.
- CSUSB: the lower-division (1000-2999) CSE and MATH courses of the current catalog
  (https://catalog.csusb.edu/coursesaz/cse/ and /math/), copied 2026-11-29 into
  `data/raw/csusb_cse_math.txt` and checked against the live pages by hash. Every CSUSB course on
  either agreement is lower-division, and the level rule would remove upper-division courses
  as candidates anyway.

## Things to know

- The official answers do not always follow course content. At UCR, ASSIST accepts `CSC-5`,
  `CSC-17A` **or** `CSC-17B` for `CS 010A`; at CSUSB it accepts only `CSC-17A` for `CSE 2020`
  (data structures), not `CSC-17C` or `CSC-18C`.
- Spot-check a few rows against the pages above before quoting accuracy numbers.

## Adding more pairs

1. Open the agreement on assist.org as described above (any department, or another target school).
2. Add one row per RCC course and target course. Use `relation=combo` when ASSIST joins RCC courses with AND.
3. Fill `agreement`, `source_url` and `retrieved`, and set `verified=yes` only for rows read off the page.
4. Add the file to `PAIRS` in `scripts/compare_matchers.py`, then run it.
