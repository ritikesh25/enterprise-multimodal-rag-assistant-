import os
from pathlib import Path

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Enterprise RAG Assistant", layout="wide")
st.title("Enterprise Multimodal RAG Assistant")
ICON = {"text": "📄", "table": "📊", "image": "🖼️"}


def show_image(path: str | None):
    if path:
        r = httpx.get(f"{API}/images/{Path(path).name}", timeout=30)
        if r.status_code == 200:
            st.image(r.content, width=320)


with st.sidebar:
    st.header("Ingest documents")
    files = st.file_uploader("PDFs or images", type=["pdf", "png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    if st.button("Index", disabled=not files):
        for f in files:
            with st.spinner(f"Parsing and indexing {f.name}..."):
                r = httpx.post(f"{API}/ingest", files={"file": (f.name, f.getvalue())}, timeout=900)
            st.write(r.json())
    try:
        st.caption(f"Model: {httpx.get(f'{API}/health', timeout=5).json()['model']}")
    except Exception:
        st.caption("API not reachable")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

if question := st.chat_input("Ask about your documents, tables or charts"):
    st.chat_message("user").markdown(question)
    with st.spinner("Retrieving and generating..."):
        history = [{"role": r, "content": c} for r, c in st.session_state.history]
        data = httpx.post(f"{API}/query", json={"question": question, "history": history}, timeout=300).json()
    with st.chat_message("assistant"):
        st.markdown(data["answer"])
        if data.get("search_query") and data["search_query"] != question:
            st.caption(f"Searched for: {data['search_query']}")
        if data["citations"]:
            st.markdown("**Sources:** " + ", ".join(
                f"{ICON.get(c['modality'], '📄')} [{c['n']}] {c['source']} p.{c['page']}" for c in data["citations"]))
            for c in data["citations"]:
                if c["modality"] == "image":
                    show_image(c["image_path"])
        with st.expander("Retrieved context"):
            for i, c in enumerate(data["contexts"], 1):
                score = f" · rerank {c['rerank_score']:.2f}" if "rerank_score" in c else ""
                st.markdown(f"**{ICON.get(c.get('modality'), '📄')} [{i}] {c['source']} p.{c['page']}**{score}")
                if c.get("modality") == "image":
                    show_image(c.get("image_path"))
                st.markdown(c.get("text") or "_(no caption)_")
    st.session_state.history += [("user", question), ("assistant", data["answer"])]
