"""Document parsing and chunking. Milestone 1: PDF text with page-level provenance."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    modality: str = "text"
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        digest = hashlib.sha1(f"{self.source}|{self.page}|{self.text}".encode()).hexdigest()
        # Qdrant accepts UUID-formatted string ids
        return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph/sentence boundaries where possible, falling back to hard cuts."""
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


def load_pdf(path: str | Path, size: int = 800, overlap: int = 120) -> list[Chunk]:
    path = Path(path)
    reader = PdfReader(str(path))
    out: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for piece in split_text(page.extract_text() or "", size, overlap):
            out.append(Chunk(text=piece, source=path.name, page=page_no))
    return out
