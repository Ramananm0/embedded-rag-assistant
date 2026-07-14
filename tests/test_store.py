import numpy as np

from embedded_rag.store import _cosine_similarity, _keyword_score, _mode_boost, _terms


def test_terms_extracts_identifiers_hex_and_numbers():
    terms = _terms("Set PWR_MGMT_1 to 0x01 after 100 ms delay")
    assert "pwr_mgmt_1" in terms
    assert "0x01" in terms
    assert "100" in terms


def test_keyword_score_rewards_register_match():
    query = _terms("WHO_AM_I returns 0x00")
    matching = "Read WHO_AM_I register, expected 0xEA. A value of 0x00 means wrong address."
    unrelated = "The bootloader copies the vector table to ITCM RAM at startup."
    assert _keyword_score(query, matching) > _keyword_score(query, unrelated)


def test_keyword_score_empty_query():
    assert _keyword_score(set(), "any text") == 0.0


def test_cosine_similarity_bounds():
    a = np.array([1.0, 0.0], dtype=np.float32)
    assert _cosine_similarity(a, a) == 1.0
    assert _cosine_similarity(a, np.array([0.0, 1.0], dtype=np.float32)) == 0.0
    assert _cosine_similarity(a, np.zeros(2, dtype=np.float32)) == 0.0


def test_mode_boost_prefers_matching_kind():
    pdf_meta = {"kind": "pdf", "source": "stm32f746_datasheet.pdf"}
    code_meta = {"kind": "code", "source": "uart_driver.c"}
    log_meta = {"kind": "text", "source": "flash_output.log"}
    assert _mode_boost("Datasheet", pdf_meta) > 0
    assert _mode_boost("Code Debug", code_meta) > 0
    assert _mode_boost("Logs", log_meta) > 0
    assert _mode_boost("Datasheet", code_meta) == 0.0
    assert _mode_boost("General", pdf_meta) == 0.0
