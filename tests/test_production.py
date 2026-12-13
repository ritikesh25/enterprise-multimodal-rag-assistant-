from rag.chunking import Chunk, chunk_elements
from rag.parsing import Element, group_segments, parse_audio, parse_file
from rag.pipeline import RAGPipeline, build_prompt, extract_citations
from rag.tracing import Trace

DOCS = [Chunk("Parental leave is 16 weeks fully paid.", "hr.pdf", 1),
        Chunk("The cafeteria opens at 8am.", "facilities.pdf", 2)]


def test_trace_records_stages_and_tokens():
    t = Trace("t")
    with t.span("a"):
        pass
    with t.span("b", as_type="generation") as sp:
        sp["usage"] = {"input": 5, "output": 3}
    out = t.end()
    assert [s["name"] for s in out["stages"]] == ["a", "b"]
    assert out["tokens"] == {"input": 5, "output": 3} and out["total_ms"] >= 0


def test_ask_returns_trace(settings, store, llm):
    store.add(DOCS)
    a = RAGPipeline(settings, store, llm).ask("parental leave")
    assert {s["name"] for s in a.trace["stages"]} == {"rewrite", "retrieve", "generate"}
    assert a.trace["tokens"]["output"] == 10


def test_stream_event_order(settings, store, llm):
    store.add(DOCS)
    events = list(RAGPipeline(settings, store, llm).ask_stream("parental leave"))
    assert events[0]["type"] == "context" and events[0]["contexts"]
    assert events[-1]["type"] == "done" and [c["n"] for c in events[-1]["citations"]] == [1, 2]
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert "[1]" in tokens


def test_stream_with_empty_index(settings, store, llm):
    events = list(RAGPipeline(settings, store, llm).ask_stream("anything"))
    assert [e["type"] for e in events] == ["context", "token", "done"]


def test_audio_segments_grouped_with_timestamps(tmp_path):
    segs = [(0, 20, "Welcome to the Q3 all-hands."), (20, 40, "Revenue was 12.9 million."),
            (40, 70, "APAC churn is our focus."), (70, 90, "Questions?")]
    groups = group_segments(segs, window=45)
    assert groups[0] == (0, 40, "Welcome to the Q3 all-hands. Revenue was 12.9 million.")
    audio = tmp_path / "allhands.mp3"
    audio.write_bytes(b"fake")
    els = parse_file(audio, tmp_path, transcriber=lambda p: segs)
    chunks = chunk_elements(els, 800, 100)
    assert {c.modality for c in chunks} == {"audio"}
    assert chunks[1].payload()["start"] == 40


def test_audio_disabled_without_transcriber(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    try:
        parse_file(audio, tmp_path)
        assert False
    except ValueError as e:
        assert "ENABLE_AUDIO" in str(e)


def test_audio_citation_has_timestamp():
    ctx = [{"source": "call.mp3", "page": 1, "text": "x", "modality": "audio", "start": 65.0, "end": 110.0}]
    assert "audio transcript, source: call.mp3, 01:05-01:50" in build_prompt("q", ctx, [])
    assert extract_citations("[1]", ctx)[0]["start"] == 65.0
