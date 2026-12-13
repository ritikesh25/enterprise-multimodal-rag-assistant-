"""Per-request tracing: stage latencies and token usage, returned with every answer and logged as JSON.
If LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set and `langfuse` is installed, spans are also sent to Langfuse.
"""
import json
import logging
import os
import time
from contextlib import contextmanager

log = logging.getLogger("rag.trace")


def _langfuse():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import get_client
        return get_client()
    except ImportError:
        return None


class Trace:
    def __init__(self, name: str, input: dict | None = None):
        self.name, self.input = name, input or {}
        self.spans: list[dict] = []
        self._t0 = time.perf_counter()
        self._lf = _langfuse()
        self._root_cm = self._lf.start_as_current_observation(name=name, as_type="chain", input=self.input) if self._lf else None
        self._root = self._root_cm.__enter__() if self._root_cm else None

    @contextmanager
    def span(self, name: str, as_type: str = "span", **attrs):
        record = {"name": name, **attrs}
        cm = self._lf.start_as_current_observation(name=name, as_type=as_type, input=attrs or None) if self._lf else None
        obs = cm.__enter__() if cm else None
        t = time.perf_counter()
        try:
            yield record
        finally:
            record["ms"] = round((time.perf_counter() - t) * 1000, 1)
            self.spans.append(record)
            if obs is not None:
                extra = {k: v for k, v in record.items() if k not in ("name", "ms")}
                if as_type == "generation":
                    obs.update(model=extra.get("model"), usage_details=extra.get("usage"), output=extra.get("output"))
                else:
                    obs.update(output=extra or None)
                cm.__exit__(None, None, None)

    def summary(self) -> dict:
        tokens = {"input": 0, "output": 0}
        for s in self.spans:
            for k, v in (s.get("usage") or {}).items():
                tokens[k] = tokens.get(k, 0) + v
        return {"total_ms": round((time.perf_counter() - self._t0) * 1000, 1), "tokens": tokens,
                "stages": [{"name": s["name"], "ms": s["ms"]} for s in self.spans]}

    def end(self, output: dict | None = None) -> dict:
        summary = self.summary()
        log.info(json.dumps({"trace": self.name, **summary}))
        if self._root is not None:
            self._root.update(output=output, metadata=summary)
            self._root_cm.__exit__(None, None, None)
            self._lf.flush()
        return summary
