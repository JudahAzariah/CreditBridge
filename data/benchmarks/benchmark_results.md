# CreditBridge end-to-end benchmark (2026-11-29)

20 synthetic RCC transcripts (130 courses), targets alternating UC Riverside and CSU San Bernardino. Model `claude-sonnet-5-5`, 4 parallel judge calls, sequence mode `advise`. Cold = empty verdict cache; warm = same transcripts again with the cache from the cold run.

| | Cold | Warm |
|---|---|---|
| Upload to report, median | 8.3s | 3.3s |
| 90th percentile | 13.6s | 4.0s |
| Slowest | 29.9s | 4.5s |
| Under 60s | 20/20 | 20/20 |
| Cost per transcript | $0.0368 | $0.0070 |
| Total cost | $0.7357 | $0.1403 |
| LLM calls / cache hits | 72 / 30 | 20 / 82 |
| Errors | 0 | 0 |

**Transcript extraction** (LLM output vs. what each PDF prints, cold run):

- Courses found: 100.0% recall, 100.0% precision
- Of the courses found: units 100.0%, grade 100.0%, term 100.0% exactly right
- Source school detected from the transcript: 20/20

**Report outcomes** (cold run, all courses): advisor 26, match 35, none 69

| Transcript | Target | Courses | Cold s | Warm s | Cold $ | Warm $ | Extraction |
|---|---|---|---|---|---|---|---|
| bench_01 | UC Riverside | 4 | 29.9 | 2.9 | 0.0422 | 0.0057 | 4/4 |
| bench_02 | CSU San Bernardino | 8 | 12.9 | 3.4 | 0.0925 | 0.0079 | 8/8 |
| bench_03 | UC Riverside | 7 | 10.3 | 3.3 | 0.0400 | 0.0072 | 7/7 |
| bench_04 | CSU San Bernardino | 7 | 8.3 | 3.3 | 0.0495 | 0.0073 | 7/7 |
| bench_05 | UC Riverside | 7 | 9.4 | 3.3 | 0.0334 | 0.0075 | 7/7 |
| bench_06 | CSU San Bernardino | 7 | 10.6 | 4.0 | 0.0615 | 0.0071 | 7/7 |
| bench_07 | UC Riverside | 4 | 13.6 | 3.0 | 0.0571 | 0.0055 | 4/4 |
| bench_08 | CSU San Bernardino | 8 | 7.3 | 4.2 | 0.0280 | 0.0081 | 8/8 |
| bench_09 | UC Riverside | 5 | 6.2 | 2.6 | 0.0245 | 0.0062 | 5/5 |
| bench_10 | CSU San Bernardino | 9 | 10.4 | 4.5 | 0.0533 | 0.0086 | 9/9 |
| bench_11 | UC Riverside | 6 | 6.4 | 3.4 | 0.0161 | 0.0067 | 6/6 |
| bench_12 | CSU San Bernardino | 7 | 8.3 | 3.1 | 0.0398 | 0.0072 | 7/7 |
| bench_13 | UC Riverside | 8 | 7.0 | 3.4 | 0.0176 | 0.0077 | 8/8 |
| bench_14 | CSU San Bernardino | 8 | 5.6 | 3.5 | 0.0165 | 0.0078 | 8/8 |
| bench_15 | UC Riverside | 4 | 2.9 | 3.0 | 0.0057 | 0.0057 | 4/4 |
| bench_16 | CSU San Bernardino | 7 | 7.4 | 3.4 | 0.0482 | 0.0071 | 7/7 |
| bench_17 | UC Riverside | 8 | 16.0 | 3.8 | 0.0562 | 0.0078 | 8/8 |
| bench_18 | CSU San Bernardino | 7 | 3.3 | 3.3 | 0.0073 | 0.0073 | 7/7 |
| bench_19 | UC Riverside | 5 | 11.2 | 3.3 | 0.0299 | 0.0063 | 5/5 |
| bench_20 | CSU San Bernardino | 4 | 5.7 | 2.6 | 0.0163 | 0.0055 | 4/4 |
