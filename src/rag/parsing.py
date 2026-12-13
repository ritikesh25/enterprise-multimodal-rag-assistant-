"""Layout-aware parsing of PDFs and images into typed elements (text, table, image).

Default backend: PyMuPDF (text + embedded images) and pdfplumber (tables).
Both are lightweight and CPU-only; a Docling backend can be swapped in later.
"""
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
import hashlib

import pymupdf as fitz
import pdfplumber

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
AUDIO_WINDOW_S = 45.0  # group transcript segments into ~45 s passages
MIN_IMAGE_SIDE = 80  # skip icons, bullets and logos


@dataclass
class Element:
    modality: str  # "text" | "table" | "image" | "audio"
    source: str
    page: int
    text: str = ""
    image_path: str | None = None
    metadata: dict = field(default_factory=dict)


def table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r and any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _save_image(data: bytes, ext: str, image_dir: Path) -> Path:
    image_dir.mkdir(parents=True, exist_ok=True)
    out = image_dir / f"{hashlib.sha1(data).hexdigest()[:16]}.{ext}"
    if not out.exists():
        out.write_bytes(data)
    return out


def parse_pdf(path: str | Path, image_dir: str | Path) -> list[Element]:
    path, image_dir = Path(path), Path(image_dir)
    elements: list[Element] = []

    with pdfplumber.open(str(path)) as plumber:
        tables_by_page = {
            i: [t for t in (table_to_markdown(rows) for rows in p.extract_tables()) if t]
            for i, p in enumerate(plumber.pages, start=1)
        }

    doc = fitz.open(str(path))
    try:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                elements.append(Element("text", path.name, page_no, text=text))
            for t_idx, md in enumerate(tables_by_page.get(page_no, [])):
                elements.append(Element("table", path.name, page_no, text=md, metadata={"table_index": t_idx}))
            for img in page.get_images(full=True):
                info = doc.extract_image(img[0])
                if min(info["width"], info["height"]) < MIN_IMAGE_SIDE:
                    continue
                saved = _save_image(info["image"], info["ext"], image_dir)
                elements.append(Element("image", path.name, page_no, image_path=str(saved)))
    finally:
        doc.close()
    return elements


def parse_image(path: str | Path, image_dir: str | Path) -> list[Element]:
    path = Path(path)
    saved = _save_image(path.read_bytes(), path.suffix.lstrip(".").lower(), Path(image_dir))
    return [Element("image", path.name, 1, image_path=str(saved))]


Transcriber = Callable[[str], Iterable[tuple[float, float, str]]]  # path -> (start, end, text) segments


def whisper_transcriber(model_size: str = "base") -> Transcriber:
    """faster-whisper (CTranslate2) on CPU with int8; install with `pip install -r requirements-audio.txt`."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(path: str):
        segments, _ = model.transcribe(path, vad_filter=True)
        return [(s.start, s.end, s.text.strip()) for s in segments]

    return transcribe


def group_segments(segments: Iterable[tuple[float, float, str]], window: float = AUDIO_WINDOW_S) -> list[tuple[float, float, str]]:
    groups, cur, start, end = [], [], None, 0.0
    for s, e, text in segments:
        if start is None:
            start = s
        if cur and e - start > window:
            groups.append((start, end, " ".join(cur)))
            cur, start = [], s
        cur.append(text)
        end = e
    if cur:
        groups.append((start, end, " ".join(cur)))
    return groups


def parse_audio(path: str | Path, transcriber: Transcriber) -> list[Element]:
    path = Path(path)
    return [Element("audio", path.name, 1, text=text, metadata={"start": round(s, 1), "end": round(e, 1)})
            for s, e, text in group_segments(transcriber(str(path)))]


def parse_file(path: str | Path, image_dir: str | Path, transcriber: Transcriber | None = None) -> list[Element]:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, image_dir)
    if suffix in IMAGE_SUFFIXES:
        return parse_image(path, image_dir)
    if suffix in AUDIO_SUFFIXES:
        if transcriber is None:
            raise ValueError("Audio ingestion is disabled: set ENABLE_AUDIO=true and install requirements-audio.txt")
        return parse_audio(path, transcriber)
    raise ValueError(f"Unsupported file type: {suffix}")
