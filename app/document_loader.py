"""Multi-format resume loader supporting PDF, DOCX, TXT, and Markdown files."""

import re
from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

def clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes from extracted resume text."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_resume_documents(file_path: str | Path) -> List[Document]:
    """Load a resume file into a list of LangChain Documents.

    Raises:
        ValueError: If the file format is unsupported or extracted text is empty.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported formats: {supported}")

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        cleaned_docs = [
            Document(page_content=clean_text(d.page_content), metadata=d.metadata)
            for d in docs
            if clean_text(d.page_content)
        ]
    elif ext == ".docx":
        docx_file = DocxDocument(str(path))
        paragraphs = [p.text.strip() for p in docx_file.paragraphs if p.text.strip()]
        for table in docx_file.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    paragraphs.append(" | ".join(row_cells))
        full_text = clean_text("\n".join(paragraphs))
        cleaned_docs = (
            [Document(page_content=full_text, metadata={"source": path.name})]
            if full_text
            else []
        )
    else:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        full_text = clean_text(raw_text)
        cleaned_docs = (
            [Document(page_content=full_text, metadata={"source": path.name})]
            if full_text
            else []
        )

    if not cleaned_docs:
        raise ValueError("No readable text could be extracted from the uploaded resume.")

    return cleaned_docs


def load_resume_from_text(resume_text: str) -> List[Document]:
    """Wrap raw resume text into a normalized LangChain Document."""
    cleaned = clean_text(resume_text)
    if not cleaned:
        raise ValueError("Resume text cannot be empty.")
    return [Document(page_content=cleaned, metadata={"source": "raw_text"})]
