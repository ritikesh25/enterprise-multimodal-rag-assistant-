"""Ingestion orchestration: parse -> caption images -> chunk -> embed + store."""
import logging
from collections import Counter
from pathlib import Path

from .chunking import chunk_elements
from .config import Settings
from .llm import LLM, caption_image
from .parsing import Transcriber, parse_file
from .store import VectorStore

log = logging.getLogger(__name__)


class Indexer:
    def __init__(self, settings: Settings, store: VectorStore, llm: LLM | None, transcriber: Transcriber | None = None):
        self.s, self.store, self.llm, self.transcriber = settings, store, llm, transcriber

    def index_file(self, path: str | Path) -> dict:
        elements = parse_file(path, self.s.image_dir, self.transcriber)
        for el in elements:
            if el.modality == "image":
                el.text = self._caption(el.image_path)
        chunks = chunk_elements(elements, self.s.chunk_size, self.s.chunk_overlap)
        self.store.add(chunks)
        return {"file": Path(path).name, "chunks_indexed": len(chunks),
                "by_modality": dict(Counter(c.modality for c in chunks))}

    def _caption(self, image_path: str) -> str:
        if not (self.s.caption_images and self.llm):
            return ""
        try:
            return caption_image(self.llm, image_path)
        except Exception as e:  # captioning is best-effort; CLIP still indexes the image
            log.warning("Captioning failed for %s: %s", image_path, e)
            return ""
