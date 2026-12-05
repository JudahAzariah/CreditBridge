"""Central configuration. Every setting can be overridden in a .env file."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- LLM -------------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL = os.getenv("CREDITBRIDGE_MODEL", "claude-sonnet-5-5")
# Seconds to wait for one API response, and how often the SDK retries connection errors,
# rate limits and server errors (with backoff) before the app reports a failure.
API_TIMEOUT = float(os.getenv("CREDITBRIDGE_API_TIMEOUT", "60"))
API_RETRIES = int(os.getenv("CREDITBRIDGE_API_RETRIES", "2"))
# USD per million tokens, used for cost logging. Defaults = Claude Sonnet 5.5 list price.
PRICE_INPUT_PER_MTOK = float(os.getenv("CREDITBRIDGE_PRICE_IN", "2.0"))
PRICE_OUTPUT_PER_MTOK = float(os.getenv("CREDITBRIDGE_PRICE_OUT", "10.0"))
# Mock mode answers LLM calls with simple regex parsing, so tests run with no API key.
MOCK_LLM = os.getenv("CREDITBRIDGE_MOCK_LLM", "0") == "1"

# --- Retrieval ---------------------------------------------------------------
# "bge" = BAAI/bge-small-en-v1.5 via fastembed (default), "tfidf" = offline fallback.
EMBEDDER = os.getenv("CREDITBRIDGE_EMBEDDER", "bge")
TOP_K = int(os.getenv("CREDITBRIDGE_TOP_K", "5"))

# --- Rules, review and caching ----------------------------------------------
# Unit + level rules run before retrieval results reach the judge (0 = off).
APPLY_RULES = os.getenv("CREDITBRIDGE_APPLY_RULES", "1") == "1"
# A community-college course the source catalog does not mark as UC-transferable (or CSU-transferable)
# cannot earn credit at a UC (or CSU). Applies only when the catalog prints these markers (1 = on).
TRANSFER_RULE = os.getenv("CREDITBRIDGE_TRANSFER_RULE", "1") == "1"
# Schools on the quarter system (comma-separated). Their units are converted to semester units.
QUARTER_SCHOOLS = {s.strip().lower() for s in
                   os.getenv("CREDITBRIDGE_QUARTER_SCHOOLS", "UC Riverside").split(",") if s.strip()}
# A source course must be worth at least this share of a candidate's units to stand in for it.
MIN_UNIT_RATIO = float(os.getenv("CREDITBRIDGE_MIN_UNIT_RATIO", "0.6"))
# Verdicts below this confidence go to "ask an advisor" instead of being reported as answers.
ADVISOR_CONFIDENCE = float(os.getenv("CREDITBRIDGE_ADVISOR_CONFIDENCE", "0.6"))
# Send a verdict to an advisor when the source course and the target course belong to lettered
# sequences (e.g. CSC-17A/17B/17C and CS 010A/010B/010C). Sequences are often articulated as a
# block, which a judge looking at one course at a time cannot see (1 = on).
SEQUENCE_REVIEW = os.getenv("CREDITBRIDGE_SEQUENCE_REVIEW", "1") == "1"
# Judge flagged sequence courses together, as a block, against every course of the target sequence.
#   off     they stay in advisor review with no block analysis
#   advise  (default) the block verdict is shown as the closest fit, but the course stays in advisor
#           review: on RCC -> UCR, confident block verdicts disagreed with ASSIST for 6 of 6 courses
#   decide  a confident block verdict becomes the course result (match / partial / none)
SEQUENCE_MODE = {"0": "off", "1": "advise"}.get(_m := os.getenv("CREDITBRIDGE_SEQUENCE_MATCHING", "advise"), _m)
SEQUENCE_MATCHING = SEQUENCE_MODE in ("advise", "decide")
SEQUENCE_DECIDE = SEQUENCE_MODE == "decide"
# Reuse a stored verdict when the same course and candidates are judged again (0 = off).
CACHE = os.getenv("CREDITBRIDGE_CACHE", "1") == "1"
# Parallel judge calls per transcript.
JUDGE_WORKERS = int(os.getenv("CREDITBRIDGE_JUDGE_WORKERS", "4"))

# --- Paths -------------------------------------------------------------------
DATA_DIR = Path(os.getenv("CREDITBRIDGE_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CATALOG_DIR = DATA_DIR / "catalogs"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
INDEX_DIR = DATA_DIR / "index"
USAGE_DB = DATA_DIR / "usage.sqlite"
CACHE_DB = DATA_DIR / "judge_cache.sqlite"
REPORT_DIR = DATA_DIR / "reports"

for _d in (RAW_DIR, CATALOG_DIR, GROUND_TRUTH_DIR, TRANSCRIPT_DIR, INDEX_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
