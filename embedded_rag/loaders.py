from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

import fitz

from .config import SUPPORTED_EXTENSIONS, TEXT_EXTENSIONS


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    chunk_index: int
    page: Optional[int] = None
    kind: str = "text"


def discover_files(paths: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.exists():
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
        elif path.is_dir():
            for candidate in path.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    if ".venv" not in candidate.parts and "rag_db" not in candidate.parts:
                        files.append(candidate)
    return sorted(set(files))


def load_chunks(files: Iterable[Path], chunk_size: int = 1200, overlap: int = 180) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            chunks.extend(_load_pdf(file_path, chunk_size, overlap))
        elif suffix in TEXT_EXTENSIONS:
            chunks.extend(_load_text_file(file_path, chunk_size, overlap))
    return chunks


def _load_pdf(path: Path, chunk_size: int, overlap: int) -> Iterator[DocumentChunk]:
    doc = fitz.open(path)
    try:
        chunk_index = 0
        for page_number, page in enumerate(doc, start=1):
            text = _clean_text(page.get_text("text"))
            for text_chunk in split_text(text, chunk_size, overlap):
                yield DocumentChunk(
                    text=text_chunk,
                    source=str(path),
                    page=page_number,
                    chunk_index=chunk_index,
                    kind="pdf",
                )
                chunk_index += 1
    finally:
        doc.close()


def _load_text_file(path: Path, chunk_size: int, overlap: int) -> Iterator[DocumentChunk]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return

    kind = "code" if path.suffix.lower() in {".c", ".h", ".cpp", ".hpp", ".py", ".ld", ".s", ".asm"} else "text"
    for chunk_index, text_chunk in enumerate(split_text(_clean_text(text), chunk_size, overlap)):
        yield DocumentChunk(
            text=text_chunk,
            source=str(path),
            chunk_index=chunk_index,
            kind=kind,
        )


def split_text(text: str, chunk_size: int, overlap: int) -> Iterator[str]:
    if not text.strip():
        return

    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            boundary = max(text.rfind("\n\n", start, end), text.rfind("\n", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            yield chunk

        if end >= text_length:
            break
        start = max(0, end - overlap)


def _clean_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\x00", " ").splitlines()]
    return "\n".join(line for line in lines if line.strip())
