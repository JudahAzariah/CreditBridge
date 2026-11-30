"""Online step 1: a transcript PDF -> validated, structured course records."""
from __future__ import annotations

from . import llm, mock
from .llm import CallStats
from .schemas import Transcript

SYSTEM = """You read unofficial college transcripts and return every completed or in-progress
course as structured data.
Rules:
- Copy the course code and title exactly as printed.
- `units` is a number. `grade` is the letter grade or P/NP/CR/NC/W/IP as printed; use null
  if there is no grade yet.
- `term` is the term label as printed (e.g. "Fall 2025").
- Skip GPA lines, totals, headers, and anything that is not a course.
- Never invent courses."""


def extract(text: str) -> tuple[Transcript, CallStats]:
    if len(text.strip()) < 20:
        raise ValueError("The transcript has no readable text. Is it a scanned image?")
    return llm.structured_call(
        operation="transcript_extract",
        system=SYSTEM,
        user=f"<source_text>\n{text}\n</source_text>",
        output_model=Transcript,
        tool_name="save_transcript",
        tool_description="Save the student's transcript as structured course records.",
        max_tokens=6000,
        mock=mock.transcript,
    )
