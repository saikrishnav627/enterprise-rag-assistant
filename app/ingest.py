"""Document loading and semantic chunking."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    chunk_index: int
    section: str = ""


def load_text(filename: str, data: bytes) -> str:
    """Extract plain text from a .txt, .md or .pdf file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def _sections(text: str) -> list[tuple[str, str]]:
    """Split markdown-style text on headings so chunks never straddle two topics."""
    sections, title, buf = [], "", []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf)))
            title, buf = line.lstrip("# ").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf)))
    return sections or [("", text)]


def chunk_document(text: str, source: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Section-aware recursive chunking: split by heading first, then by paragraph/sentence."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for section, body in _sections(text):
        for piece in splitter.split_text(body):
            piece = piece.strip()
            if not piece:
                continue
            idx = len(chunks)
            digest = hashlib.sha1(f"{source}:{idx}:{piece}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=piece, source=source, chunk_index=idx, section=section))
    return chunks
