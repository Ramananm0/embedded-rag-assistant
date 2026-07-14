# Embedded RAG Assistant

A **fully local** retrieval-augmented generation (RAG) pipeline for embedded-systems
engineering. Index your datasheets, reference manuals, firmware source, linker
scripts, and build logs — then ask questions and get answers with source citations.
No API keys, no cloud, no data leaving your machine.

Built from a firmware engineer's perspective: the retrieval layer is tuned for the
things embedded work actually revolves around — register names, hex constants,
error codes, and HAL function names.

## Why this exists

General-purpose RAG demos fall apart on embedded documentation. Pure vector
similarity thinks `PWR_MGMT_1` and `PWR_MGMT_2` are basically the same thing —
a firmware engineer knows the difference is a broken driver. This project fixes
that with **hybrid retrieval**:

```
score = 0.72 · cosine(query, chunk)      ← semantic similarity (nomic-embed-text)
      + 0.24 · keyword_overlap           ← exact match on identifiers, hex values, error codes
      + mode_boost                       ← prefers datasheets / code / logs per assistant mode
```

The keyword tokenizer is identifier-aware: it extracts C identifiers
(`HAL_UART_Transmit_DMA`), hex constants (`0xEA`), and numbers as atomic terms,
so a query about `WHO_AM_I = 0x00` lands on the exact register-map paragraph.

## Architecture

```mermaid
flowchart LR
    A[PDF / .c .h / .ld / .log / .md ...] --> B[Loader + chunker<br/>page-aware, boundary-snapped]
    B --> C[Ollama embeddings<br/>nomic-embed-text]
    C --> D[(Local JSON<br/>vector store)]
    Q[Question] --> E[Hybrid retrieval<br/>vector + keyword + mode boost]
    D --> E
    E --> F[Ollama LLM<br/>qwen2.5-coder:7b]
    F --> G[Answer with<br/>source citations]
```

Everything runs on-device through [Ollama](https://ollama.com). The vector store is
plain JSON with NumPy cosine similarity — zero database dependencies, easy to
inspect, and fast enough for personal knowledge bases (thousands of chunks).

## Features

- **Ingests real project artifacts**: PDFs (PyMuPDF), C/C++ sources and headers,
  Python, linker scripts, assembly, STM32CubeMX `.ioc` files, logs, JSON/YAML.
- **Four assistant modes** — General, Datasheet, Code Debug, Logs — each biases
  retrieval and prompts the model with mode-specific instructions (e.g. Datasheet
  mode: "do not guess missing electrical values").
- **Grounded answers**: the LLM is instructed to answer only from retrieved
  context and cite `[Source N]` labels; every answer lists its sources with scores.
- **Two interfaces**: a Streamlit chat UI and a CLI (`python -m embedded_rag`).
- **Incremental indexing**: chunk IDs are content-hashed, so re-ingesting only
  updates what changed.

## Quickstart

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Ramananm0/embedded-rag-assistant.git
cd embedded-rag-assistant
python -m venv .venv
source .venv/Scripts/activate        # Git Bash on Windows; use activate.bat for cmd
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
```

Index the bundled sample knowledge base (STM32 UART/DMA notes, an ICM-20948
register reference, a build-and-flash log) and ask a question:

```bash
python -m embedded_rag ingest knowledge
python -m embedded_rag ask "IMU WHO_AM_I reads 0x00 instead of 0xEA, what are the likely causes?" --mode "Code Debug"
```

Example output (real run, RTX 4050 laptop):

```
Direct Answer:
The likely causes for the IMU WHO_AM_I reading 0x00 instead of 0xEA are:
1. Wrong I2C Address: check the AD0 strap.
2. SDA/SCL swapped.
3. Device not fully reset before reading WHO_AM_I.

Debug Checklist:
1. Verify the correct I2C address (check AD0 strap). ...

Sources:
  [1] sample_build_flash.log (score 0.563)
  [2] icm20948_register_notes.txt (score 0.509)
  ...
```

Or launch the chat UI:

```bash
streamlit run app.py
```

Point it at your own project folder from the sidebar — it will pick up datasheet
PDFs, firmware sources, and logs in one pass.

## CLI reference

```
python -m embedded_rag ingest <paths...>   [--chunk-size 1200] [--overlap 180]
python -m embedded_rag ask "<question>"    [--mode General|Datasheet|"Code Debug"|Logs]
                                           [--model qwen2.5-coder:7b] [--top-k 6] [--show-sources]
python -m embedded_rag stats
python -m embedded_rag reset
```

Defaults can be overridden with the `EMBEDDED_RAG_LLM` and `EMBEDDED_RAG_EMBED`
environment variables. Any Ollama chat model works — larger models
(e.g. `qwen3-coder:30b`) give noticeably better datasheet reasoning if your GPU
can hold them.

## Project layout

```
embedded_rag/
  config.py     model defaults, supported file types
  loaders.py    PDF/text/code loading and boundary-aware chunking
  store.py      JSON vector store, hybrid scoring
  rag.py        prompt building, mode instructions, answer generation
  llm.py        Ollama chat call
  cli.py        command-line interface
app.py          Streamlit chat UI
knowledge/      sample embedded docs for a self-contained demo
tests/          pytest suite (chunking, scoring, CLI) — no Ollama required
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the deterministic core (chunk splitting, identifier-aware keyword
scoring, mode boosting, CLI error paths) and runs without Ollama, so it works in CI.

## Roadmap

- [ ] Rank-fusion retrieval (RRF) instead of weighted-sum scoring
- [ ] Table-aware PDF extraction for register maps
- [ ] Chunk-level reranking with a cross-encoder
- [ ] SQLite + `sqlite-vec` backend for larger corpora

## License

MIT
