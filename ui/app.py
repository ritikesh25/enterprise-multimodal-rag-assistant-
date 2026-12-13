import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Enterprise RAG Assistant", layout="wide")
st.title("Enterprise Multimodal RAG Assistant")

with st.sidebar:
    st.header("Ingest documents")
    files = st.file_uploader("PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Index", disabled=not files):
        for f in files:
            r = httpx.post(f"{API}/ingest", files={"file": (f.name, f.getvalue(), "application/pdf")}, timeout=600)
            st.write(r.json())
    try:
        st.caption(f"Model: {httpx.get(f'{API}/health', timeout=5).json()['model']}")
    except Exception:
        st.caption("API not reachable")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

if question := st.chat_input("Ask about your documents"):
    st.chat_message("user").markdown(question)
    with st.spinner("Retrieving and generating..."):
        data = httpx.post(f"{API}/query", json={"question": question}, timeout=300).json()
    with st.chat_message("assistant"):
        st.markdown(data["answer"])
        if data["citations"]:
            st.markdown("**Sources:** " + ", ".join(f"[{c['n']}] {c['source']} p.{c['page']}" for c in data["citations"]))
        with st.expander("Retrieved context"):
            for i, c in enumerate(data["contexts"], 1):
                st.markdown(f"**[{i}] {c['source']} p.{c['page']}** (score {c['score']:.3f})\n\n{c['text']}")
    st.session_state.history += [("user", question), ("assistant", data["answer"])]
