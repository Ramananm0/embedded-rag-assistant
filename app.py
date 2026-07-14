from __future__ import annotations

from pathlib import Path

import streamlit as st

from embedded_rag.config import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL
from embedded_rag.loaders import discover_files, load_chunks
from embedded_rag.rag import answer_question, format_source
from embedded_rag.store import VectorStore


st.set_page_config(page_title="Embedded RAG Assistant", page_icon=":material/memory:", layout="wide")


@st.cache_resource(show_spinner=False)
def get_store(embed_model: str) -> VectorStore:
    return VectorStore(embed_model=embed_model)


def main() -> None:
    st.title("Embedded RAG Assistant")

    with st.sidebar:
        st.header("Knowledge Base")
        llm_model = st.text_input("Answer model", value=DEFAULT_LLM_MODEL)
        embed_model = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
        mode = st.radio(
            "Assistant mode",
            options=["General", "Datasheet", "Code Debug", "Logs"],
            horizontal=False,
        )
        top_k = st.slider("Retrieved chunks", min_value=3, max_value=12, value=6)

        st.divider()
        paths_text = st.text_area(
            "Files or folders to ingest",
            value=str(Path(__file__).resolve().parent / "knowledge"),
            height=120,
        )
        chunk_size = st.slider("Chunk size", min_value=600, max_value=2400, value=1200, step=100)
        overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=180, step=10)

        store = get_store(embed_model)
        st.caption(f"Stored chunks: {store.count()}")

        if st.button("Ingest / Update", type="primary", use_container_width=True):
            paths = [line.strip() for line in paths_text.splitlines() if line.strip()]
            files = discover_files(paths)
            if not files:
                st.warning("No supported files found.")
            else:
                try:
                    with st.spinner(f"Reading {len(files)} files and embedding chunks..."):
                        chunks = load_chunks(files, chunk_size=chunk_size, overlap=overlap)
                        added = store.add_chunks(chunks)
                    st.success(f"Indexed {added} chunks from {len(files)} files.")
                except Exception as exc:
                    st.error(
                        "Ingestion failed. Make sure Ollama is running and the embedding model is installed: "
                        f"`ollama pull {embed_model}`."
                    )
                    st.exception(exc)

        if st.button("Reset Vector DB", use_container_width=True):
            store.reset()
            st.success("Vector database reset.")

    question = st.chat_input("Ask about datasheets, firmware, drivers, RTOS, logs, or your project code")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving context and asking local model..."):
                    answer, contexts = answer_question(store, question, llm_model, top_k=top_k, mode=mode)
            except Exception as exc:
                answer = (
                    "I could not answer because Ollama is not reachable or the selected model is missing. "
                    f"Run `ollama pull {llm_model}` and `ollama pull {embed_model}`, then try again."
                )
                contexts = []
                st.error(answer)
                st.exception(exc)
            st.markdown(answer)

            with st.expander("Sources"):
                for index, item in enumerate(contexts, start=1):
                    metadata = item["metadata"]
                    st.markdown(f"**Source {index}: {format_source(metadata)}**")
                    st.caption(
                        "score "
                        f"{item.get('score', 0.0):.3f} | vector {item.get('vector_score', 0.0):.3f} | "
                        f"keyword {item.get('keyword_score', 0.0):.3f}"
                    )
                    source_path = Path(metadata.get("source", ""))
                    if source_path.exists():
                        st.caption(str(source_path))
                    st.code(item["text"][:1800], language=None)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
