"""Turn a PDF, Markdown or text file into small passages that can be cited."""

import io
import re
from dataclasses import dataclass

MAX_CHARS = 900


@dataclass
class Chunk:
    title: str
    section: str
    page: int | None
    content: str


def _pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    if name.lower().endswith((".md", ".txt")):
        return [(None, data.decode("utf-8", errors="replace"))]
    raise ValueError(f"Unsupported file type: {name}")


def _split_long(block: str) -> list[str]:
    """Split an oversized block on line and sentence ends, hard-wrapping only as a last resort."""
    parts: list[str] = []
    current = ""
    for piece in re.split(r"(?<=[.!?])\s+|\n", block):
        while len(piece) > MAX_CHARS:
            cut = piece.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            parts.append(piece[:cut])
            piece = piece[cut:].strip()
        if current and len(current) + len(piece) + 1 > MAX_CHARS:
            parts.append(current)
            current = ""
        current = f"{current}\n{piece}".strip()
    return parts + ([current] if current else [])


def chunk_document(name: str, data: bytes) -> list[Chunk]:
    """Chunks never cross a Markdown heading or a PDF page, so each citation points somewhere real."""
    title = re.sub(r"[-_]+", " ", name.rsplit("/", 1)[-1].rsplit(".", 1)[0]).strip().title()
    chunks: list[Chunk] = []
    for page, text in _pages(name, data):
        section, buffer = "", ""

        def flush():
            nonlocal buffer
            if buffer.strip():
                chunks.append(Chunk(title, section, page, buffer.strip()))
            buffer = ""

        for block in re.split(r"\n\s*\n|\n(?=#{1,6} )", text):
            block = block.strip()
            if not block:
                continue
            heading = re.match(r"#{1,6} +(.+)", block)
            if heading:
                flush()
                section = heading.group(1).strip()
                block = block[heading.end() :].strip()
                if not block:
                    continue
            for part in _split_long(block):
                if buffer and len(buffer) + len(part) + 2 > MAX_CHARS:
                    flush()
                buffer = f"{buffer}\n\n{part}".strip()
        flush()
    return chunks
