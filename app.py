"""
Askly - Smart HelpDesk Assistant. Streamlit UI with context-aware chat and source transparency.
"""
import streamlit as st

from config import GEMINI_API_KEY
from ingest import build_and_save_indexes
from retrieval import hybrid_retrieve
from chain import generate_answer

st.set_page_config(page_title="Askly", page_icon="💬", layout="centered")

st.title("💬 Askly — Smart HelpDesk Assistant")
st.caption("RAG-powered • Context-aware • Source-grounded • Coding Ninjas GenAI Project")

if not GEMINI_API_KEY:
    st.warning("Add **GEMINI_API_KEY** to `.env` for full RAG answers. Fallback mode will show raw context only.")

# Ensure indexes exist (build on first run)
from pathlib import Path
_faiss_path = Path(__file__).resolve().parent / "faiss_index"
if not _faiss_path.exists() or not (_faiss_path / "index.faiss").exists():
    if st.button("Build search index (first run)", type="primary"):
        with st.spinner("Loading knowledge base and building FAISS + BM25 indexes..."):
            try:
                n = build_and_save_indexes()
                st.success(f"Index built from {n} chunks. Refresh the page and ask a question.")
                st.rerun()
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Build failed: {e}")
    st.stop()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources"):
                for s in msg["sources"]:
                    st.caption(f"**{s['source']}**")
                    st.text(s["snippet"][:300] + "..." if len(s["snippet"]) > 300 else s["snippet"])

if prompt := st.chat_input("Ask about leave, password reset, onboarding..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer..."):
            retrieved = hybrid_retrieve(prompt, top_k=5)
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
            answer, sources = generate_answer(prompt, retrieved, chat_history=history)
        st.markdown(answer)
        if sources:
            with st.expander("📎 Sources (grounded in enterprise docs)"):
                for s in sources:
                    st.caption(f"**{s['source']}**")
                    st.text(s["snippet"][:300] + "..." if len(s["snippet"]) > 300 else s["snippet"])
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

st.divider()
st.caption("Askly • Hybrid retrieval (FAISS + BM25) • Gemini • Streamlit • Python 3.12+")
