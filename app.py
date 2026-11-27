"""Streamlit UI:  python -m streamlit run app.py"""
import streamlit as st
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from src.llm import get_llm
from src.pipeline import ResearchPipeline
from src.tools import web_search, fetch_text

st.set_page_config(page_title="Multi-Agent Research Assistant", layout="wide")
st.title("Multi-Agent Research Assistant")
st.caption("Planner → Researcher → Summarizer → Fact-Checker → Writer")

question = st.text_input("Research question", placeholder="e.g. How do retrieval-augmented generation systems reduce hallucinations?")
mock = st.sidebar.checkbox("Mock mode (no API key, fake answers)", value=False)
n_q = st.sidebar.slider("Search queries", 1, 5, 3)
n_s = st.sidebar.slider("Max sources", 2, 10, 6)

if st.button("Research", type="primary") and question.strip():
    try:
        pipe = ResearchPipeline(get_llm(mock), web_search, fetch_text, n_queries=n_q, max_sources=n_s)
        with st.status("Agents working...", expanded=True) as status:
            res = pipe.run(question, progress=lambda n: st.write(f"{n} agent working..."))
            status.update(label="Done", state="complete")
    except Exception as e:
        st.error(f"Run failed: {e}")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Sources", len(res.sources))
    c2.metric("Claims checked", len(res.checks))
    c3.metric("Grounding score", f"{res.grounding_score:.0%}")

    t_report, t_plan, t_src, t_fact, t_trace = st.tabs(["Report", "Plan", "Sources", "Fact-check", "Trace"])
    with t_report:
        st.markdown(res.report)
        st.download_button("Download report.md", res.report, file_name="report.md")
    with t_plan:
        st.write(res.queries)
    with t_src:
        for s in res.sources:
            st.markdown(f"**[{s.id}] [{s.title}]({s.url})**")
            st.caption(res.notes.get(s.id, "(no note)"))
    with t_fact:
        icon = {"supported": "✅", "weak": "⚠️", "unsupported": "❌"}
        for c in res.checks:
            st.write(f"{icon[c['verdict']]} {c['claim']}  — sources {c['source_ids']}")
    with t_trace:
        st.table(res.trace)
