from types import SimpleNamespace

from rag.config import Settings
from rag.llm import GeminiLLM

USAGE = SimpleNamespace(prompt_token_count=42, candidates_token_count=7)


class FakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(text="Q3 was 12.9 [1].", usage_metadata=USAGE)

    def generate_content_stream(self, **kw):
        self.calls.append(kw)
        for t in ["Q3 ", "was ", "12.9 [1]."]:
            yield SimpleNamespace(text=t, usage_metadata=None)
        yield SimpleNamespace(text="", usage_metadata=USAGE)


def make():
    models = FakeModels()
    s = Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite", max_output_tokens=600)
    return GeminiLLM(s, client=SimpleNamespace(models=models)), models


def test_complete_sends_system_images_and_token_cap(tmp_path):
    img = tmp_path / "chart.png"
    img.write_bytes(b"\x89PNG fake")
    llm, models = make()
    assert llm.complete("be grounded", "question", images=[str(img)]) == "Q3 was 12.9 [1]."
    call = models.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].system_instruction == "be grounded" and call["config"].max_output_tokens == 600
    parts = call["contents"][0].parts
    assert parts[0].inline_data.mime_type == "image/png" and parts[0].inline_data.data == b"\x89PNG fake"
    assert parts[-1].text == "question"
    assert llm.last_usage == {"input": 42, "output": 7}


def test_stream_yields_tokens_and_records_usage():
    llm, _ = make()
    assert "".join(llm.stream("s", "u")) == "Q3 was 12.9 [1]."
    assert llm.last_usage == {"input": 42, "output": 7}
