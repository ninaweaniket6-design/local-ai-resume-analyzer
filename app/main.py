"""FastAPI entrypoint for the Local AI Resume Analyzer."""

import os
import tempfile
from pathlib import Path
from typing import Optional

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.document_loader import SUPPORTED_EXTENSIONS
from app.rag_pipeline import ResumeAnalyzerPipeline
from app.schemas import EvaluationResult, HealthResponse, TextAnalysisRequest

settings = get_settings()

app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=(
        "Privacy-first local RAG & LLM pipeline built with FastAPI, LangChain, "
        "and Ollama to extract and evaluate candidate-role alignment."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_pipeline(cfg: Settings = Depends(get_settings)) -> ResumeAnalyzerPipeline:
    """FastAPI dependency returning the RAG analyzer pipeline."""
    return ResumeAnalyzerPipeline(settings=cfg)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(cfg: Settings = Depends(get_settings)) -> HealthResponse:
    """Verify API status and inspect available local Ollama models."""
    available_models: list[str] = []
    ollama_reachable = False

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{cfg.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                ollama_reachable = True
                data = resp.json()
                available_models = [m.get("name", "") for m in data.get("models", [])]
    except httpx.HTTPError:
        ollama_reachable = False

    return HealthResponse(
        status="ok" if ollama_reachable else "degraded",
        ollama_reachable=ollama_reachable,
        ollama_base_url=cfg.ollama_base_url,
        configured_chat_model=cfg.ollama_chat_model,
        configured_embed_model=cfg.ollama_embed_model,
        available_models=available_models,
    )


@app.post("/api/v1/analyze", response_model=EvaluationResult, tags=["Analysis"])
async def analyze_resume_file(
    resume: UploadFile = File(..., description="Resume file (.pdf, .docx, .txt, or .md)"),
    job_description: str = Form(..., min_length=20, description="Target job description"),
    chat_model: Optional[str] = Form(
        default=None, description="Optional Ollama chat model override"
    ),
    pipeline: ResumeAnalyzerPipeline = Depends(get_pipeline),
    cfg: Settings = Depends(get_settings),
) -> EvaluationResult:
    """Upload a resume file and evaluate candidate-role alignment."""
    filename = resume.filename or ""
    ext = Path(filename).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {supported}",
        )

    contents = await resume.read()
    max_bytes = cfg.max_file_size_mb * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {cfg.max_file_size_mb} MB.",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        return pipeline.analyze_file(
            file_path=tmp_path,
            job_description=job_description,
            chat_model_override=chat_model or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Evaluation pipeline failed: {exc}. "
                "Verify Ollama is running and required models are pulled."
            ),
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/v1/analyze-text", response_model=EvaluationResult, tags=["Analysis"])
async def analyze_resume_text(
    payload: TextAnalysisRequest,
    pipeline: ResumeAnalyzerPipeline = Depends(get_pipeline),
) -> EvaluationResult:
    """Evaluate raw resume text against a job description."""
    try:
        return pipeline.analyze_text(
            resume_text=payload.resume_text,
            job_description=payload.job_description,
            chat_model_override=payload.chat_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Evaluation pipeline failed: {exc}. "
                "Verify Ollama is running and required models are pulled."
            ),
        ) from exc
