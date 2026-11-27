"""Interactive Streamlit frontend for the Local AI Resume Analyzer."""

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Local AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
)

st.title("Local AI Resume Analyzer")
st.caption("Privacy-first candidate-role alignment powered by FastAPI, LangChain RAG, and Ollama")

with st.sidebar:
    st.header("System Status")
    selected_model = None
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=3).json()
        if health.get("ollama_reachable"):
            st.success("Ollama connected")
            models = health.get("available_models", [])
            default_model = health.get("configured_chat_model", "llama3.1:8b")
            options = sorted(set([default_model] + models))
            selected_model = st.selectbox(
                "Ollama Chat Model",
                options=options,
                index=options.index(default_model),
            )
            st.info(f"Embedding Model: `{health.get('configured_embed_model')}`")
        else:
            st.warning("FastAPI is up, but Ollama is unreachable.")
    except requests.RequestException:
        st.error(f"Cannot reach FastAPI backend at {API_BASE_URL}")
        st.code("uvicorn app.main:app --reload", language="bash")

col_left, col_right = st.columns(2)

with col_left:
    uploaded_file = st.file_uploader(
        "Upload Candidate Resume",
        type=["pdf", "docx", "txt", "md"],
        help="Resumes are processed strictly locally.",
    )

with col_right:
    job_description = st.text_area(
        "Paste Job Description",
        height=220,
        placeholder="Paste the full role requirements, responsibilities, and preferred stack...",
    )

analyze_clicked = st.button("Analyze Candidate Alignment", type="primary", use_container_width=True)

if analyze_clicked:
    if not uploaded_file:
        st.error("Please upload a resume file first.")
    elif len(job_description.strip()) < 20:
        st.error("Please enter a job description (at least 20 characters).")
    else:
        with st.spinner("Indexing resume chunks & evaluating alignment locally..."):
            try:
                files_payload = {
                    "resume": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                }
                form_data = {"job_description": job_description}
                if selected_model:
                    form_data["chat_model"] = selected_model

                response = requests.post(
                    f"{API_BASE_URL}/api/v1/analyze",
                    files=files_payload,
                    data=form_data,
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()

                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Match Score", f"{result['match_score']} / 100")
                m2.metric("Recommendation", result["recommendation"])
                profile = result["candidate_profile"]
                exp = profile.get("estimated_years_experience")
                m3.metric("Est. Experience", f"{exp} yrs" if exp is not None else "N/A")
                meta = result["metadata"]
                m4.metric("Latency", f"{meta['latency_seconds']}s")

                st.subheader(
                    f"Executive Summary — {profile.get('candidate_name', 'Candidate')} "
                    f"({profile.get('current_or_recent_role', 'Role N/A')})"
                )
                st.write(result["executive_summary"])

                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    st.subheader("Matching Skills")
                    if result["matching_skills"]:
                        st.markdown(" • ".join(f"`{s}`" for s in result["matching_skills"]))
                    else:
                        st.write("None explicitly matched.")
                with s_col2:
                    st.subheader("Missing Skills / Gaps")
                    if result["missing_skills"]:
                        st.markdown(" • ".join(f"`{s}`" for s in result["missing_skills"]))
                    else:
                        st.write("No major gaps identified.")

                if result.get("requirement_breakdown"):
                    st.subheader("Requirement-by-Requirement Evidence")
                    st.dataframe(
                        result["requirement_breakdown"],
                        use_container_width=True,
                        hide_index=True,
                    )

                b_col1, b_col2 = st.columns(2)
                with b_col1:
                    st.subheader("Key Strengths")
                    for item in result.get("strengths", []):
                        st.markdown(f"- {item}")
                with b_col2:
                    st.subheader("Actionable Improvement Tips")
                    for tip in result.get("improvement_tips", []):
                        st.markdown(f"- {tip}")

                with st.expander("Pipeline Telemetry & Raw JSON"):
                    st.json(result)

            except requests.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Analysis failed: {detail}")
            except requests.RequestException as exc:
                st.error(f"Request error: {exc}")
