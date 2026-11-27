"""CLI benchmark runner to evaluate sample resumes against the sample JD locally."""

from pathlib import Path

from app.rag_pipeline import ResumeAnalyzerPipeline

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def main() -> None:
    jd_path = SAMPLES_DIR / "sample_job_description.txt"
    job_description = jd_path.read_text(encoding="utf-8")

    pipeline = ResumeAnalyzerPipeline()
    sample_resumes = [
        ("Strong Candidate", SAMPLES_DIR / "sample_resume_strong.txt"),
        ("Gap Candidate", SAMPLES_DIR / "sample_resume_gap.txt"),
    ]

    print("=" * 65)
    print("Local AI Resume Analyzer — Sample Benchmark")
    print("=" * 65)

    for label, resume_path in sample_resumes:
        print(f"\nRunning evaluation: {label} ({resume_path.name})...")
        result = pipeline.analyze_file(str(resume_path), job_description)
        print(f"  Candidate:      {result.candidate_profile.candidate_name}")
        print(f"  Match Score:    {result.match_score}/100 ({result.recommendation})")
        print(f"  Matched Skills: {', '.join(result.matching_skills[:8])}")
        print(f"  Missing Skills: {', '.join(result.missing_skills[:8])}")
        print(
            f"  Telemetry:      {result.metadata.latency_seconds}s | "
            f"{result.metadata.chunks_indexed} chunks | "
            f"mode={result.metadata.retrieval_mode}"
        )


if __name__ == "__main__":
    main()
