from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import ollama

from .config import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, VECTOR_STORE_PATH
from .loaders import DocumentChunk


class VectorStore:
    def __init__(
        self,
        db_path: Path = VECTOR_STORE_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.db_path = db_path
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = self._load()

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0

        existing = {row["id"]: row for row in self.rows}
        for chunk in chunks:
            chunk_id = _chunk_id(chunk)
            existing[chunk_id] = {
                "id": chunk_id,
                "text": chunk.text,
                "embedding": _embed(self.embed_model, chunk.text),
                "metadata": {
                    "source": chunk.source,
                    "page": chunk.page or 0,
                    "chunk_index": chunk.chunk_index,
                    "kind": chunk.kind,
                },
            }

        self.rows = list(existing.values())
        self._save()
        return len(chunks)

    def query(self, question: str, top_k: int = 6, mode: str = "general") -> List[Dict[str, Any]]:
        if not self.rows:
            return []

        query_embedding = np.array(_embed(self.embed_model, question), dtype=np.float32)
        query_terms = _terms(question)
        scored: List[Dict[str, Any]] = []
        for row in self.rows:
            row_embedding = np.array(row["embedding"], dtype=np.float32)
            vector_score = _cosine_similarity(query_embedding, row_embedding)
            keyword_score = _keyword_score(query_terms, row["text"])
            kind_boost = _mode_boost(mode, row["metadata"])
            score = (0.72 * vector_score) + (0.24 * keyword_score) + kind_boost
            scored.append(
                {
                    "text": row["text"],
                    "metadata": row["metadata"],
                    "distance": 1.0 - vector_score,
                    "keyword_score": keyword_score,
                    "score": score,
                    "vector_score": vector_score,
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self.rows)

    def reset(self) -> None:
        self.rows = []
        self._save()

    def _load(self) -> List[Dict[str, Any]]:
        if not self.db_path.exists():
            return []
        try:
            return json.loads(self.db_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self) -> None:
        self.db_path.write_text(json.dumps(self.rows, ensure_ascii=True), encoding="utf-8")


def _embed(model: str, text: str) -> List[float]:
    response = ollama.embeddings(model=model, prompt=text)
    return response["embedding"]


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _terms(text: str) -> Set[str]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9A-Fa-f]+|\d+", text)
    return {token.lower() for token in tokens if len(token) > 1}


def _keyword_score(query_terms: Set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    text_terms = _terms(text)
    if not text_terms:
        return 0.0
    exact_overlap = len(query_terms.intersection(text_terms)) / len(query_terms)
    phrase_bonus = 0.0
    lowered = text.lower()
    for term in query_terms:
        if term in lowered:
            phrase_bonus += 1.0
    phrase_bonus = min(1.0, phrase_bonus / max(1, len(query_terms)))
    return min(1.0, (0.75 * exact_overlap) + (0.25 * phrase_bonus))


def _mode_boost(mode: str, metadata: Dict[str, Any]) -> float:
    kind = metadata.get("kind", "")
    source = str(metadata.get("source", "")).lower()
    normalized = mode.lower()
    if normalized == "datasheet" and (kind == "pdf" or "datasheet" in source or "manual" in source):
        return 0.04
    if normalized == "code debug" and kind == "code":
        return 0.05
    if normalized == "logs" and (kind == "text" or source.endswith(".log")):
        return 0.04
    return 0.0


def _chunk_id(chunk: DocumentChunk) -> str:
    digest = hashlib.sha1(f"{chunk.source}:{chunk.page}:{chunk.chunk_index}:{chunk.text[:80]}".encode()).hexdigest()
    return digest
