"""Public Streamlit interface for the research workflow."""
from __future__ import annotations

import os
import logging
from pathlib import Path
import uuid

import streamlit as st

st.set_page_config(page_title="Multi-Agent Research Workflow", page_icon="📚", layout="centered")


def _copy_secrets_to_environment() -> str:
    """Copy flat Streamlit secrets before importing config, then return the Gemini key."""
    secret_values: dict[str, object] = {}
    try:
        secret_values = dict(st.secrets)
    except Exception:
        # Streamlit raises when no local secrets.toml exists; local .env is supported below.
        secret_values = {}

    for name, value in secret_values.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ[str(name)] = str(value)

    from dotenv import load_dotenv

    load_dotenv()
    api_key = str(secret_values.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in Streamlit secrets or the local environment.")

    # Existing config.py reads GOOGLE_API_KEY; bridge the deployment secret without changing core config.
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["BUS_TYPE"] = "memory"
    os.environ["MESSAGE_BUS"] = "in_memory"
    os.environ["LLM_PROVIDER"] = "gemini"
    return api_key


@st.cache_resource
def load_corpus(corpus_path: str):
    """Load and index the corpus once for this app process."""
    from retrieval import Retriever

    return Retriever.from_jsonl(corpus_path)


def _run_question(question_text: str):
    api_key = _copy_secrets_to_environment()

    # Import only after syncing Streamlit secrets because config.py validates on import.
    from config import Settings
    from planner import GeminiClient, Planner
    from agents import Specialists
    from messaging import InMemoryBus
    from schemas import Question

    # The core planner logs caught exceptions; keep those details out of public logs.
    planner_logger = logging.getLogger("planner")
    planner_logger.handlers[:] = [logging.NullHandler()]
    planner_logger.propagate = False

    settings = Settings.from_env()
    corpus_path = Path(settings.corpus_path)
    if not corpus_path.is_absolute():
        corpus_path = Path(__file__).resolve().parent / corpus_path
    retriever = load_corpus(str(corpus_path.resolve()))
    client = GeminiClient(api_key, settings.model_name, settings.api_timeout_seconds)
    specialists = Specialists(retriever, settings.top_k, model_name=settings.model_name)
    planner = Planner(specialists, client=client, bus=InMemoryBus(), step_limit=settings.step_limit,
                      run_id=f"streamlit-{uuid.uuid4().hex[:12]}")
    question = Question(id=f"ui-{uuid.uuid4().hex[:12]}", text=question_text)
    return planner.run(question), {document.id: document.title for document in retriever.documents}


st.title("Multi-Agent Research Workflow")
st.write("Ask a question about the fictional employee and expense policy corpus.")

if "runs_used" not in st.session_state:
    st.session_state.runs_used = 0

with st.form("research_question_form"):
    question_text = st.text_input("Your question", max_chars=300, placeholder="e.g. Compare annual leave and sick leave rules")
    submitted = st.form_submit_button("Research")

st.caption(f"Runs used this session: {st.session_state.runs_used} of 5")

if submitted:
    if st.session_state.runs_used >= 5:
        st.warning("You have reached the five-run limit for this browser session.")
    elif not question_text.strip():
        st.info("Enter a question to start the research run.")
    else:
        st.session_state.runs_used += 1
        try:
            with st.spinner("Retrieving evidence, checking claims, and preparing an answer…"):
                run, document_titles = _run_question(question_text.strip())
            if run.termination_reason == "error" or run.answer is None:
                st.error("The research run could not be completed. Check the Gemini configuration and try again later.")
            else:
                st.subheader("Answer")
                st.write(run.answer.text)
                st.markdown("**Citations**")
                if run.answer.citations:
                    for document_id in run.answer.citations:
                        title = document_titles.get(document_id, "Title unavailable")
                        st.write(f"- **{document_id}** — {title}")
                else:
                    st.write("No documents cited.")
                st.markdown(f"**Termination reason:** `{run.termination_reason}`")
                st.markdown(f"**Reflection changed answer:** `{str(run.reflection_changed_answer).lower()}`")
        except Exception:
            # Do not surface exception text or a traceback to public visitors.
            st.error("The research run could not be completed. Check the Gemini configuration and try again later.")
