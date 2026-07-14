from __future__ import annotations

import ollama


def generate_answer(model: str, prompt: str) -> str:
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an embedded-systems engineering assistant. "
                    "Answer only from the supplied context. If the context is insufficient, say so. "
                    "Be practical, precise, and cite the source labels provided in the context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.1},
    )
    return response["message"]["content"].strip()
