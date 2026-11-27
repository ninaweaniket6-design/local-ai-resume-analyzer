"""Pydantic schemas for API requests, responses, and structured LLM outputs."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class RequirementExtraction(BaseModel):
    """Structured list of key requirements extracted from a job description."""

    role_title: str = Field(..., description="Target job title from the job description")
    requirements: List[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Up to 8 concise, testable skill or experience requirements from the JD",
    )


class RequirementAlignment(BaseModel):
    """Per-requirement evaluation grounded in retrieved resume evidence."""

    requirement: str = Field(..., description="Specific job requirement being evaluated")
    status: Literal["met", "partial", "missing"] = Field(
        ..., description="Whether the candidate meets, partially meets, or lacks this requirement"
    )
    evidence: str = Field(
        ..., description="Direct quote or factual summary from the resume, or 'No evidence found'"
    )


class CandidateProfile(BaseModel):
    """High-level structured profile extracted from the resume."""

    candidate_name: str = Field(default="Unknown", description="Candidate name if present")
    current_or_recent_role: str = Field(
        default="Not specified", description="Most recent job title or academic focus"
    )
    estimated_years_experience: Optional[float] = Field(
        default=None, ge=0, description="Estimated years of relevant professional experience"
    )
    core_skills: List[str] = Field(
        default_factory=list, description="Primary technical and domain skills found in resume"
    )


class LLMEvaluationOutput(BaseModel):
    """Structured evaluation generated directly by the local Ollama LLM."""

    match_score: int = Field(
        ..., ge=0, le=100, description="Overall candidate-role alignment score from 0 to 100"
    )
    recommendation: Literal["Strong Match", "Good Match", "Partial Match", "Weak Match"] = Field(
        ..., description="Hiring alignment tier based on match_score and evidence"
    )
    candidate_profile: CandidateProfile
    matching_skills: List[str] = Field(
        ..., description="Skills explicitly evidenced in both the resume and JD"
    )
    missing_skills: List[str] = Field(
        ..., description="Important JD skills absent from the resume"
    )
    requirement_breakdown: List[RequirementAlignment] = Field(
        ..., description="Requirement-by-requirement alignment assessment"
    )
    strengths: List[str] = Field(
        ..., description="Top candidate strengths relevant to the role"
    )
    improvement_tips: List[str] = Field(
        ..., description="Concrete, actionable ways to strengthen alignment"
    )
    executive_summary: str = Field(
        ..., description="Concise 2-4 sentence summary grounded strictly in resume evidence"
    )


class PipelineMetadata(BaseModel):
    """Execution telemetry attached to each analysis response."""

    chat_model: str
    embed_model: str
    retrieval_mode: Literal["hybrid", "semantic"]
    chunks_indexed: int
    evidence_chunks_retrieved: int
    latency_seconds: float


class EvaluationResult(LLMEvaluationOutput):
    """Final API response combining LLM evaluation with pipeline telemetry."""

    metadata: PipelineMetadata


class TextAnalysisRequest(BaseModel):
    """JSON payload for analyzing raw resume text directly."""

    resume_text: str = Field(..., min_length=30, description="Plain text contents of the resume")
    job_description: str = Field(..., min_length=20, description="Target job description")
    chat_model: Optional[str] = Field(
        default=None, description="Optional Ollama chat model override (e.g., qwen2.5:7b)"
    )


class HealthResponse(BaseModel):
    """Service and local Ollama connectivity status."""

    status: Literal["ok", "degraded"]
    ollama_reachable: bool
    ollama_base_url: str
    configured_chat_model: str
    configured_embed_model: str
    available_models: List[str] = Field(default_factory=list)
