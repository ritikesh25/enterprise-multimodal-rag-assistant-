from rag.indexer import Indexer
from rag.pipeline import RAGPipeline, build_prompt, extract_citations


def test_end_to_end_multimodal(sample_pdf, settings, store, llm):
    stats = Indexer(settings, store, llm).index_file(sample_pdf)
    assert stats["by_modality"] == {"text": 1, "table": 1, "image": 1}

    answer = RAGPipeline(settings, store, llm).ask("What was Q3 revenue in the chart?")
    modalities = {c["modality"] for c in answer.contexts}
    assert {"table", "image"} <= modalities
    # the retrieved image itself is sent to the multimodal LLM
    assert len(llm.calls[-1]["images"]) == 1
    assert [c["n"] for c in answer.citations] == [1, 2]


def test_prompt_marks_attached_images():
    ctx = [{"source": "a.pdf", "page": 1, "text": "x", "modality": "table"},
           {"source": "a.pdf", "page": 2, "text": "chart", "modality": "image", "image_path": "/i.png"}]
    prompt = build_prompt("q", ctx, [2])
    assert "[1] (table, source: a.pdf, page 1)" in prompt
    assert "correspond to passages [2]" in prompt
    cites = extract_citations("see [2] and [9]", ctx)
    assert cites == [{"n": 2, "source": "a.pdf", "page": 2, "modality": "image", "image_path": "/i.png"}]


def test_empty_index(settings, store, llm):
    assert RAGPipeline(settings, store, llm).ask("anything").text.startswith("No documents")
