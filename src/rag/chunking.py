"""Turn parsed elements into retrievable chunks with stable ids and provenance."""
from dataclasses import dataclass, field
import hashlib
import uuid

from .parsing import Element


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    modality: str = "text"
    image_path: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        key = f"{self.source}|{self.page}|{self.modality}|{self.image_path}|{self.text}"
        return str(uuid.UUID(hashlib.sha1(key.encode()).hexdigest()[:32]))

    def payload(self) -> dict:
        return {"text": self.text, "source": self.source, "page": self.page,
                "modality": self.modality, "image_path": self.image_path, **self.metadata}


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on sentence boundaries where possible, falling back to hard cuts."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("? ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_table(markdown: str, max_chars: int) -> list[str]:
    """Split large tables by rows, repeating the header so every piece stays self-describing."""
    lines = markdown.splitlines()
    if len(markdown) <= max_chars or len(lines) <= 3:
        return [markdown]
    header, rows = lines[:2], lines[2:]
    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(header + current + [row])) > max_chars:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def chunk_elements(elements: list[Element], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for el in elements:
        if el.modality == "text":
            chunks += [Chunk(t, el.source, el.page, "text", metadata=el.metadata) for t in split_text(el.text, size, overlap)]
        elif el.modality == "table":
            chunks += [Chunk(t, el.source, el.page, "table", metadata=el.metadata) for t in split_table(el.text, size * 2)]
        elif el.modality == "audio":
            # transcript windows are already passage-sized; keep their timestamps for citations
            chunks.append(Chunk(el.text, el.source, el.page, "audio", metadata=el.metadata))
        elif el.modality == "image":
            # Caption is filled in by the indexer; it makes images searchable by meaning, not only by CLIP.
            chunks.append(Chunk(el.text, el.source, el.page, "image", image_path=el.image_path, metadata=el.metadata))
    return chunks
