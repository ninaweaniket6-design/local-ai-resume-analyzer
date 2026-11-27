"""End-to-end Hybrid RAG and Local Ollama Evaluation Pipeline."""

import time
from collections import defaultdict
from typing import List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.document_loader import load_resume_documents, load_resume_from_text
from app.schemas import (
    EvaluationResult,
    LLMEvaluationOutput,
    PipelineMetadata,
    RequirementExtraction,
)


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60,
    top_n: int = 6,
) -> List[Document]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = defaultdict(float)
    doc_lookup: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            key = doc.page_content
            doc_lookup[key] = doc
            scores[key] += 1.0 / (k + rank)

    sorted_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    return [doc_lookup[key] for key in sorted_keys[:top_n]]


class ResumeAnalyzerPipeline:
    """Orchestrates chunking, hybrid retrieval, requirement extraction, and scoring."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def _split_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        return chunks if chunks else documents

    def _build_chat_llm(self, model_override: Optional[str] = None) -> ChatOllama:
        model_name = model_override or self.settings.ollama_chat_model
        return ChatOllama(
            model=model_name,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.llm_temperature,
        )

    def _extract_requirements(
        self, llm: ChatOllama, job_description: str
    ) -> RequirementExtraction:
        """Extract discrete requirements from the JD to guide targeted retrieval."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a technical recruiting assistant. Extract the target role title "
                    "and up to 8 concrete, verifiable requirements (technical skills, tools, "
                    "domain experience, education) from the job description.",
                ),
                ("human", "Job Description:\n{job_description}"),
            ]
        )
        structured_llm = llm.with_structured_output(RequirementExtraction)
        chain = prompt | structured_llm
        return chain.invoke({"job_description": job_description})

    def _retrieve_evidence(
        self,
        chunks: List[Document],
        queries: List[str],
    ) -> List[Document]:
        """Retrieve relevant resume chunks using Hybrid (FAISS + BM25) or Semantic search."""
        k = min(self.settings.retrieval_k, len(chunks))

        embeddings = OllamaEmbeddings(
            model=self.settings.ollama_embed_model,
            base_url=self.settings.ollama_base_url,
        )
        vectorstore = FAISS.from_documents(chunks, embeddings)
        semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

        bm25_retriever = None
        if self.settings.use_hybrid_retrieval and len(chunks) > 1:
            bm25_retriever = BM25Retriever.from_documents(chunks)
            bm25_retriever.k = k

        all_rankings: List[List[Document]] = []
        for query in queries:
            all_rankings.append(semantic_retriever.invoke(query))
            if bm25_retriever is not None:
                all_rankings.append(bm25_retriever.invoke(query))

        max_evidence = min(max(k * 2, 8), len(chunks))
        return reciprocal_rank_fusion(all_rankings, top_n=max_evidence)

    def _evaluate_alignment(
        self,
        llm: ChatOllama,
        job_description: str,
        extracted: RequirementExtraction,
        evidence_docs: List[Document],
    ) -> LLMEvaluationOutput:
        """Score candidate-role alignment strictly grounded in retrieved resume evidence."""
        evidence_block = "\n\n---\n\n".join(
            f"[Excerpt {idx + 1}]\n{doc.page_content}"
            for idx, doc in enumerate(evidence_docs)
        )
        requirements_list = "\n".join(f"- {req}" for req in extracted.requirements)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an objective senior technical recruiter. Evaluate the candidate's "
                    "fit for the role strictly using the provided resume excerpts. "
                    "Never invent or assume skills that do not appear in the excerpts. "
                    "Scoring rubric: 85-100 Strong Match, 70-84 Good Match, "
                    "45-69 Partial Match, 0-44 Weak Match. "
                    "You MUST populate matching_skills, missing_skills, and include one "
                    "requirement_breakdown entry (with status and exact resume evidence) "
                    "for EVERY item listed in Extracted Key Requirements.",
                ),
                (
                    "human",
                    "Target Role: {role_title}\n\n"
                    "Extracted Key Requirements:\n{requirements}\n\n"
                    "Full Job Description:\n{job_description}\n\n"
                    "Retrieved Resume Evidence:\n{evidence}",
                ),
            ]
        )
        structured_llm = llm.with_structured_output(LLMEvaluationOutput)
        chain = prompt | structured_llm
        return chain.invoke(
            {
                "role_title": extracted.role_title,
                "requirements": requirements_list,
                "job_description": job_description,
                "evidence": evidence_block,
            }
        )

    def analyze_documents(
        self,
        documents: List[Document],
        job_description: str,
        chat_model_override: Optional[str] = None,
    ) -> EvaluationResult:
        """Run the full RAG + structured evaluation workflow on loaded documents."""
        start_time = time.perf_counter()

        chunks = self._split_documents(documents)
        llm = self._build_chat_llm(chat_model_override)

        extracted = self._extract_requirements(llm, job_description)
        retrieval_queries = [job_description] + extracted.requirements
        evidence_docs = self._retrieve_evidence(chunks, retrieval_queries)

        evaluation = self._evaluate_alignment(
            llm=llm,
            job_description=job_description,
            extracted=extracted,
            evidence_docs=evidence_docs,
        )

        elapsed = round(time.perf_counter() - start_time, 2)
        metadata = PipelineMetadata(
            chat_model=chat_model_override or self.settings.ollama_chat_model,
            embed_model=self.settings.ollama_embed_model,
            retrieval_mode="hybrid" if self.settings.use_hybrid_retrieval else "semantic",
            chunks_indexed=len(chunks),
            evidence_chunks_retrieved=len(evidence_docs),
            latency_seconds=elapsed,
        )

        return EvaluationResult(**evaluation.model_dump(), metadata=metadata)

    def analyze_file(
        self,
        file_path: str,
        job_description: str,
        chat_model_override: Optional[str] = None,
    ) -> EvaluationResult:
        """Load a resume file from disk and evaluate it against a job description."""
        documents = load_resume_documents(file_path)
        return self.analyze_documents(documents, job_description, chat_model_override)

    def analyze_text(
        self,
        resume_text: str,
        job_description: str,
        chat_model_override: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate raw resume text against a job description."""
        documents = load_resume_from_text(resume_text)
        return self.analyze_documents(documents, job_description, chat_model_override)
