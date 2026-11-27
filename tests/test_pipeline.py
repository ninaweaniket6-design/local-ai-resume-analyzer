"""Unit tests for document loading and hybrid Reciprocal Rank Fusion."""

from pathlib import Path

import pytest
from docx import Document as DocxDocument
from langchain_core.documents import Document

from app.document_loader import clean_text, load_resume_documents, load_resume_from_text
from app.rag_pipeline import reciprocal_rank_fusion


def test_clean_text_normalizes_whitespace():
    raw = "Python\t\tDeveloper\x00\n\n\n\nFastAPI   Engineer  "
    assert clean_text(raw) == "Python Developer\n\nFastAPI Engineer"


def test_load_txt_resume(tmp_path: Path):
    resume_file = tmp_path / "resume.txt"
    resume_file.write_text("Jane Doe\nPython FastAPI Engineer", encoding="utf-8")
    docs = load_resume_documents(resume_file)
    assert len(docs) == 1
    assert "FastAPI Engineer" in docs[0].page_content


def test_load_docx_resume(tmp_path: Path):
    docx_path = tmp_path / "resume.docx"
    doc = DocxDocument()
    doc.add_paragraph("John Smith - ML Engineer")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Skills"
    table.cell(0, 1).text = "LangChain, Ollama"
    doc.save(docx_path)

    docs = load_resume_documents(docx_path)
    assert len(docs) == 1
    assert "John Smith" in docs[0].page_content
    assert "Ollama" in docs[0].page_content


def test_unsupported_extension_raises(tmp_path: Path):
    bad_file = tmp_path / "resume.exe"
    bad_file.write_text("binary", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_resume_documents(bad_file)


def test_load_resume_from_text_empty_raises():
    with pytest.raises(ValueError, match="cannot be empty"):
        load_resume_from_text("   \n\t  ")


def test_reciprocal_rank_fusion_promotes_consensus_docs():
    doc_a = Document(page_content="FastAPI and LangChain RAG experience")
    doc_b = Document(page_content="Docker and CI/CD pipelines")
    doc_c = Document(page_content="Frontend React styling")

    dense_ranking = [doc_b, doc_a, doc_c]
    bm25_ranking = [doc_a, doc_c]

    fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], top_n=2)
    assert len(fused) == 2
    assert fused[0].page_content == doc_a.page_content
