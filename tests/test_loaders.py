from pathlib import Path

from embedded_rag.loaders import discover_files, load_chunks, split_text


def test_split_text_respects_chunk_size():
    text = "word " * 1000
    chunks = list(split_text(text, chunk_size=200, overlap=40))
    assert chunks
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_split_text_overlap_carries_context():
    text = "\n".join(f"line {i} with some content" for i in range(100))
    chunks = list(split_text(text, chunk_size=300, overlap=60))
    assert len(chunks) > 1
    # The tail of each chunk should reappear at the head of the next one.
    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-20:].strip().split()[-1] in current


def test_split_text_empty_input():
    assert list(split_text("", 100, 20)) == []
    assert list(split_text("   \n  ", 100, 20)) == []


def test_split_text_prefers_line_boundaries():
    text = ("alpha " * 30 + "\n\n" + "beta " * 30).strip()
    chunks = list(split_text(text, chunk_size=200, overlap=20))
    assert any(chunk.endswith("alpha") for chunk in chunks)


def test_discover_files_skips_venv_and_unsupported(tmp_path: Path):
    (tmp_path / "notes.md").write_text("# notes", encoding="utf-8")
    (tmp_path / "firmware.c").write_text("int main(void) { return 0; }", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    hidden = tmp_path / ".venv" / "lib"
    hidden.mkdir(parents=True)
    (hidden / "module.py").write_text("x = 1", encoding="utf-8")

    found = discover_files([str(tmp_path)])
    names = {path.name for path in found}
    assert names == {"notes.md", "firmware.c"}


def test_load_chunks_tags_code_kind(tmp_path: Path):
    source = tmp_path / "driver.c"
    source.write_text("void uart_init(void) {\n /* init */ \n}\n" * 40, encoding="utf-8")
    chunks = load_chunks([source], chunk_size=300, overlap=50)
    assert chunks
    assert all(chunk.kind == "code" for chunk in chunks)
    assert all(chunk.source == str(source) for chunk in chunks)
