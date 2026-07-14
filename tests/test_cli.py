import pytest

from embedded_rag.cli import main


def test_ingest_with_no_matching_files_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("embedded_rag.cli.VectorStore", _FakeStoreFactory())
    exit_code = main(["ingest", str(tmp_path / "does-not-exist")])
    assert exit_code == 1
    assert "No supported files" in capsys.readouterr().err


def test_ask_with_empty_store_returns_error(monkeypatch, capsys):
    monkeypatch.setattr("embedded_rag.cli.VectorStore", _FakeStoreFactory())
    exit_code = main(["ask", "what is the I2C address?"])
    assert exit_code == 1
    assert "empty" in capsys.readouterr().err


def test_stats_reports_count(monkeypatch, capsys):
    monkeypatch.setattr("embedded_rag.cli.VectorStore", _FakeStoreFactory(count=7))
    exit_code = main(["stats"])
    assert exit_code == 0
    assert "7" in capsys.readouterr().out


def test_missing_command_exits():
    with pytest.raises(SystemExit):
        main([])


class _FakeStoreFactory:
    def __init__(self, count: int = 0):
        self._count = count

    def __call__(self, embed_model: str):
        factory = self

        class _FakeStore:
            db_path = "fake/vectors.json"

            def count(self):
                return factory._count

            def reset(self):
                factory._count = 0

        return _FakeStore()
