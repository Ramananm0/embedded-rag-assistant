from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from .llm import generate_answer
from .store import VectorStore


def answer_question(
    store: VectorStore,
    question: str,
    model: str,
    top_k: int = 6,
    mode: str = "General",
) -> Tuple[str, List[Dict]]:
    contexts = store.query(question, top_k=top_k, mode=mode)
    prompt = _build_prompt(question, contexts, mode)
    answer = generate_answer(model, prompt)
    return answer, contexts


def format_source(metadata: Dict) -> str:
    source = metadata.get("source", "unknown")
    page = int(metadata.get("page") or 0)
    name = Path(source).name
    if page:
        return f"{name}, page {page}"
    return name


def _build_prompt(question: str, contexts: List[Dict], mode: str) -> str:
    context_text = "\n\n".join(
        f"[Source {index + 1}: {format_source(item['metadata'])}]\n{item['text']}"
        for index, item in enumerate(contexts)
    )
    mode_instruction = _mode_instruction(mode)
    return f"""Use the context below to answer the embedded-engineering question.

Mode:
{mode}

Mode-specific behavior:
{mode_instruction}

Question:
{question}

Context:
{context_text}

Answer requirements:
- Give the direct answer first.
- Include source labels like [Source 1] when using evidence.
- If useful, give a short debug checklist.
- If the context does not contain enough evidence, say what is missing.
"""


def _mode_instruction(mode: str) -> str:
    normalized = mode.lower()
    if normalized == "datasheet":
        return (
            "Prioritize exact electrical limits, register addresses, bit fields, timing values, "
            "startup sequences, package/pin details, and conditions from datasheets or manuals. "
            "Do not guess missing values."
        )
    if normalized == "code debug":
        return (
            "Prioritize source-code evidence, initialization order, pin configuration, clocks, "
            "interrupts, DMA, return codes, and likely embedded failure causes. Provide a short, "
            "ordered debug checklist when the question describes a failure."
        )
    if normalized == "logs":
        return (
            "Prioritize error messages, timestamps, build output, compiler diagnostics, flashing logs, "
            "and runtime traces. Explain the likely root cause and the next command or file to inspect."
        )
    return (
        "Balance datasheet, source-code, notes, and logs. Keep the answer practical for firmware "
        "debugging and cite every important claim."
    )
