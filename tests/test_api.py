"""FastAPI endpoint tests with mocked RAG pipeline (runs offline in CI)."""

from fastapi.testclient import TestClient

from app.main import app, get_pipeline
from app.schemas import (
    CandidateProfile,
    EvaluationResult,
    PipelineMetadata,
    RequirementAlignment,
)


class MockPipeline:
    """Deterministic stub pipeline for fast API testing without Ollama."""

    def _mock_result(self) -> EvaluationResult:
        return EvaluationResult(
            match_score=88,
            recommendation="Strong Match",
            candidate_profile=CandidateProfile(
                candidate_name="Aarav Sharma",
                current_or_recent_role="Applied AI Engineer",
                estimated_years_experience=4.5,
                core_skills=["Python", "FastAPI", "LangChain", "Ollama"],
            ),
            matching_skills=["Python", "FastAPI", "LangChain", "Ollama"],
            missing_skills=["Kubernetes"],
            requirement_breakdown=[
                RequirementAlignment(
                    requirement="FastAPI experience",
                    status="met",
                    evidence="Architected document intelligence API using FastAPI.",
                )
            ],
            strengths=["Hands-on hybrid RAG and local Ollama deployment"],
            improvement_tips=["Add measurable latency benchmarks to project bullets"],
            executive_summary="Strong alignment across Python, FastAPI, and local RAG workflows.",
            metadata=PipelineMetadata(
                chat_model="llama3.1:8b",
                embed_model="nomic-embed-text",
                retrieval_mode="hybrid",
                chunks_indexed=4,
                evidence_chunks_retrieved=4,
                latency_seconds=1.25,
            ),
        )

    def analyze_file(self, file_path: str, job_description: str, chat_model_override=None):
        return self._mock_result()

    def analyze_text(self, resume_text: str, job_description: str, chat_model_override=None):
        return self._mock_result()


app.dependency_overrides[get_pipeline] = lambda: MockPipeline()
client = TestClient(app)


def test_analyze_text_endpoint():
    payload = {
        "resume_text": "Aarav Sharma - Senior Python Engineer with FastAPI, LangChain, and Ollama.",
        "job_description": "Hiring a Python AI Engineer skilled in FastAPI, LangChain, and RAG.",
    }
    response = client.post("/api/v1/analyze-text", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["match_score"] == 88
    assert body["recommendation"] == "Strong Match"
    assert body["metadata"]["retrieval_mode"] == "hybrid"


def test_analyze_file_endpoint_accepts_txt():
    response = client.post(
        "/api/v1/analyze",
        files={"resume": ("resume.txt", b"Python FastAPI LangChain Engineer", "text/plain")},
        data={"job_description": "Seeking a Python developer experienced in FastAPI and RAG."},
    )
    assert response.status_code == 200
    assert response.json()["match_score"] == 88


def test_analyze_file_rejects_unsupported_extension():
    response = client.post(
        "/api/v1/analyze",
        files={"resume": ("resume.png", b"fake-image-bytes", "image/png")},
        data={"job_description": "Seeking a Python developer experienced in FastAPI and RAG."},
    )
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]
