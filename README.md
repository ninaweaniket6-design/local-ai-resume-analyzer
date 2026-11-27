# Local AI Resume Analyzer

An end-to-end, privacy-first **Retrieval-Augmented Generation (RAG)** and **Local LLM** pipeline built with **Python**, **FastAPI**, **LangChain**, and **Ollama** to extract candidate information and evaluate candidate-role alignment completely offline.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-black)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Key Features

- **100% Local & Private:** Powered by local Ollama chat and embedding models—no resumes or job descriptions ever leave your machine.
- **Hybrid RAG Retrieval:** Combines semantic vector search (**FAISS** + `nomic-embed-text`) with lexical keyword matching (**BM25**) via Reciprocal Rank Fusion (RRF) so exact tool names and acronyms aren't missed.
- **Requirement-by-Requirement Evidence Extraction:** Parses key criteria from the job description first, then retrieves targeted resume evidence for each criterion.
- **Structured JSON Evaluation:** Uses Pydantic schemas with LangChain structured outputs to produce consistent match scores (`0–100`), matched/missing skills, per-requirement evidence, and actionable resume improvement tips.
- **Multi-Format Ingestion:** Supports `.pdf`, `.docx`, `.txt`, and `.md` resumes.
- **Production-Ready API + Optional UI:** FastAPI backend with Swagger docs, health checks, Docker support, GitHub Actions CI, and an interactive Streamlit dashboard.

---

## Architecture

```text
Resume (PDF/DOCX/TXT) + Job Description
                 │
                 ▼
     [ Document Loader & Chunker ]
       PyPDF / python-docx + RecursiveCharacterTextSplitter
                 │
                 ├──────────────────────────────┐
                 ▼                              ▼
    [ FAISS Vector Store ]             [ BM25 Keyword Index ]
     (Ollama nomic-embed-text)           (Exact Term Match)
                 │                              │
                 └──────────────┬───────────────┘
                                ▼
             [ Reciprocal Rank Fusion (Hybrid Retriever) ]
                                ▲
     [ JD Requirement Extractor (Local Ollama LLM) ]
                                │
                                ▼
       [ Structured Candidate-Role Evaluator (Pydantic) ]
                                │
                                ▼
       JSON Report (Score, Skill Gaps, Evidence, Tips)
```

---

## Project Structure

```text
local-ai-resume-analyzer/
├── app/
│   ├── __init__.py
│   ├── config.py             # Environment-driven configuration
│   ├── document_loader.py    # PDF, DOCX, TXT/MD parsing & validation
│   ├── main.py               # FastAPI application & REST endpoints
│   ├── rag_pipeline.py       # Hybrid RAG (FAISS + BM25) & LLM evaluation chain
│   └── schemas.py            # Pydantic request/response & LLM output models
├── frontend/
│   └── streamlit_app.py      # Interactive Streamlit web interface
├── samples/
│   ├── sample_job_description.txt
│   ├── sample_resume_strong.txt
│   └── sample_resume_gap.txt
├── scripts/
│   └── evaluate_samples.py   # CLI benchmark script for sample resumes
├── tests/
│   ├── test_api.py           # FastAPI endpoint tests (mocked LLM)
│   └── test_pipeline.py      # Loader & hybrid retrieval unit tests
├── .github/workflows/ci.yml  # GitHub Actions CI (lint + pytest)
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com/)** installed and running locally.

Pull the default chat and embedding models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

> **Low-RAM Tip:** If your machine has 8 GB RAM, swap `OLLAMA_CHAT_MODEL` in `.env` to a smaller model such as `llama3.2:3b` or `qwen2.5:3b`.

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/local-ai-resume-analyzer.git
cd local-ai-resume-analyzer

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Start the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

Interactive Swagger UI will be available at **http://127.0.0.1:8000/docs**.

### 3. (Optional) Launch the Streamlit Frontend

In a second terminal:

```bash
streamlit run frontend/streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Analyze a Resume File (`POST /api/v1/analyze`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/analyze" \
  -F "resume=@samples/sample_resume_strong.txt" \
  -F "job_description=$(cat samples/sample_job_description.txt)"
```

### Analyze Raw Text (`POST /api/v1/analyze-text`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/analyze-text" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Jane Doe - Python Backend Engineer with 4 years FastAPI, Docker, PostgreSQL, and LangChain RAG pipelines.",
    "job_description": "Seeking a Backend AI Engineer experienced with Python, FastAPI, LangChain, and Docker."
  }'
```

---

## Running Benchmarks & Tests

Run unit tests (no live Ollama server required):

```bash
pytest -v
```

Run end-to-end sample evaluation against your local Ollama instance:

```bash
python scripts/evaluate_samples.py
```

---

## Docker Deployment

Ensure Ollama is running on your host machine, then start both the API and UI containers:

```bash
docker compose up --build
```

- **FastAPI Docs:** http://localhost:8000/docs
- **Streamlit UI:** http://localhost:8501

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
