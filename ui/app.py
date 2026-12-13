import json
import os
from pathlib import Path

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Enterprise RAG Assistant", layout="wide")
st.title("Enterprise Multimodal RAG Assistant")
ICON = {"text": "📄", "table": "📊", "image": "🖼️", "audio": "🎧"}
SAMPLE_QUESTIONS = [
    "Which quarter of 2025 had the highest revenue?",
    "What is the churn rate in Europe?",
    "What does control SEC-4471 require?",
    "How long are financial records retained?",
    "How long is parental leave?",
]


class APIError(Exception):
    pass


def client_headers() -> dict:
    """Forward the visitor's IP so the API can rate-limit per person, not per Streamlit server."""
    try:
        fwd = st.context.headers.get("X-Forwarded-For") or st.context.ip_address or ""
    except Exception:
        fwd = ""
    return {"X-Forwarded-For": fwd} if fwd else {}


def where(c: dict) -> str:
    if c.get("modality") == "audio" and "start" in c:
        return f"{c['source']} @ {int(c['start'] // 60):02d}:{int(c['start'] % 60):02d}"
    return f"{c['source']} p.{c['page']}"


def show_image(path: str | None):
    if path:
        r = httpx.get(f"{API}/images/{Path(path).name}", timeout=30)
        if r.status_code == 200:
            st.image(r.content, width=320)


def stream_answer(payload: dict, state: dict):
    with httpx.stream("POST", f"{API}/query/stream", json=payload, headers=client_headers(), timeout=300) as r:
        if r.status_code != 200:
            r.read()
            raise APIError(r.json().get("detail", f"Error {r.status_code}"))
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "token":
                yield event["text"]
            else:
                state.update(event)


try:
    health = httpx.get(f"{API}/health", timeout=5).json()
except Exception:
    health = {}

with st.sidebar:
    if health.get("demo"):
        st.header("Public demo")
        st.markdown(
            "Preloaded with 5 sample enterprise PDFs: two annual reports, a security policy, a superseded draft "
            "policy and an HR handbook, with tables and a chart. Uploads are off here; "
            "[run it locally](https://github.com/ritikesh25/enterprise-multimodal-rag-assistant-) to use your own files.")
        st.caption("Limited to a few questions per hour per visitor.")
    elif health:
        st.header("Ingest documents")
        types = [t.lstrip(".") for t in health.get("supported", [".pdf", ".png", ".jpg", ".jpeg", ".webp"])]
        files = st.file_uploader("PDFs, images" + (" or audio" if health.get("audio") else ""), type=types,
                                 accept_multiple_files=True)
        if st.button("Index", disabled=not files):
            for f in files:
                with st.spinner(f"Parsing and indexing {f.name}..."):
                    r = httpx.post(f"{API}/ingest", files={"file": (f.name, f.getvalue())}, timeout=1800)
                st.write(r.json())
    else:
        st.info("The backend is starting up (loading models and sample documents). Refresh in a minute.")
    st.caption(f"Model: {health.get('model', 'not connected')}")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

picked = None
if health.get("demo") and not st.session_state.history:
    st.markdown("**Try a sample question:**")
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, q in zip(cols, SAMPLE_QUESTIONS):
        if col.button(q, use_container_width=True):
            picked = q

typed = st.chat_input("Ask about your documents, tables, charts or recordings")
if question := (typed or picked):
    st.chat_message("user").markdown(question)
    history = [{"role": r, "content": c} for r, c in st.session_state.history]
    state: dict = {}
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_answer({"question": question, "history": history}, state))
        except APIError as e:
            st.warning(str(e))
            st.stop()
        if state.get("search_query") and state["search_query"] != question:
            st.caption(f"Searched for: {state['search_query']}")
        cites = state.get("citations", [])
        if cites:
            st.markdown("**Sources:** " + ", ".join(f"{ICON.get(c['modality'], '📄')} [{c['n']}] {where(c)}" for c in cites))
            for c in cites:
                if c["modality"] == "image":
                    show_image(c["image_path"])
        if trace := state.get("trace"):
            stages = " · ".join(f"{s['name']} {s['ms']:.0f} ms" for s in trace["stages"])
            st.caption(f"{trace['total_ms']:.0f} ms total ({stages}) · tokens in/out "
                       f"{trace['tokens'].get('input', 0)}/{trace['tokens'].get('output', 0)}")
        with st.expander("Retrieved context"):
            for i, c in enumerate(state.get("contexts", []), 1):
                score = f" · rerank {c['rerank_score']:.2f}" if "rerank_score" in c else ""
                st.markdown(f"**{ICON.get(c.get('modality'), '📄')} [{i}] {where(c)}**{score}")
                if c.get("modality") == "image":
                    show_image(c.get("image_path"))
                st.markdown(c.get("text") or "_(no caption)_")
    st.session_state.history += [("user", question), ("assistant", answer)]
