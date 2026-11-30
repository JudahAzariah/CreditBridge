"""FastAPI backend exposing the same pipeline as JSON endpoints.

Run:  uvicorn api:app --reload      then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from creditbridge import __version__, baseline, catalog_ingest, config, judge, report, transcript
from creditbridge.llm import LLMError
from creditbridge.pdf_text import read_text
from creditbridge.schemas import JudgedMatch, MatchResult, Transcript, TranscriptCourse

app = FastAPI(title="CreditBridge API", version=__version__)


class ExtractResponse(BaseModel):
    transcript: Transcript
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    attempts: int


class MatchRequest(BaseModel):
    source_school: str
    target_school: str
    courses: list[TranscriptCourse]


@app.get("/health")
def health():
    return {"ok": True, "model": config.MODEL, "mock": config.MOCK_LLM, "embedder": config.EMBEDDER}


@app.get("/catalogs")
def catalogs():
    return [{"school": s, "courses": len(catalog_ingest.load(s))} for s in catalog_ingest.list_schools()]


@app.post("/transcripts/extract", response_model=ExtractResponse)
async def extract_transcript(file: UploadFile = File(...)):
    text = read_text(await file.read(), file.filename or "upload.pdf")
    try:
        tr, s = transcript.extract(text)
    except (LLMError, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    return ExtractResponse(transcript=tr, input_tokens=s.input_tokens, output_tokens=s.output_tokens,
                           cost_usd=s.cost_usd, latency_ms=s.latency_ms, attempts=s.attempts)


@app.post("/match/baseline", response_model=list[MatchResult])
def match(req: MatchRequest):
    if req.target_school not in catalog_ingest.list_schools():
        raise HTTPException(status_code=404, detail=f"No catalog for {req.target_school}")
    return baseline.match_transcript(req.courses, source_school=req.source_school,
                                     target_school=req.target_school)


@app.post("/match/judge", response_model=list[JudgedMatch])
def match_judge(req: MatchRequest):
    """Baseline retrieval plus the LLM judge. One LLM call per course."""
    if req.target_school not in catalog_ingest.list_schools():
        raise HTTPException(status_code=404, detail=f"No catalog for {req.target_school}")
    try:
        return judge.judge_transcript(req.courses, source_school=req.source_school,
                                      target_school=req.target_school)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/report", response_model=report.TransferReport)
async def transfer_report(file: UploadFile = File(...), target_school: str = Form(...),
                          source_school: str | None = Form(None)):
    """The whole pipeline: transcript PDF in, transfer report out (match / partial / none / advisor)."""
    text = read_text(await file.read(), file.filename or "upload.pdf")
    try:
        return report.run(text, target_school=target_school, source_school=source_school)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
