from __future__ import annotations

import pytest

from utrinsight_clean import InvalidSequenceError
from utrinsight_clean.config import PreprocessingConfig
from utrinsight_clean.preprocessing import preprocess_sequence


@pytest.fixture
def cfg():
    return PreprocessingConfig()


def test_dna_to_rna(cfg):
    orig, cleaned, canonical, warns = preprocess_sequence("ACGT" * 10, cfg)
    assert "T" not in canonical
    assert canonical == "ACGU" * 10


def test_uppercase(cfg):
    _, _, canonical, _ = preprocess_sequence("acgu" * 10, cfg)
    assert canonical == "ACGU" * 10


def test_strip_whitespace(cfg):
    _, _, canonical, _ = preprocess_sequence("AC GU\n" * 7 + "AC GU", cfg)
    assert " " not in canonical
    assert "\n" not in canonical


def test_mixed_tu_error(cfg):
    with pytest.raises(InvalidSequenceError, match="both T and U"):
        preprocess_sequence("ACGTU" * 6, cfg)


def test_mixed_tu_allowed():
    cfg = PreprocessingConfig(allow_mixed_t_u=True)
    _, _, canonical, warns = preprocess_sequence("ACGTU" * 6, cfg)
    assert any("Mixed" in w for w in warns)
    assert canonical == "ACGUU" * 6


def test_invalid_chars_error(cfg):
    with pytest.raises(InvalidSequenceError, match="Invalid characters"):
        preprocess_sequence("ACGNACGNACGNACGNACGNACGNACGNACGN", cfg)


def test_invalid_chars_warn():
    cfg = PreprocessingConfig(invalid_sequence_action="warn")
    _, _, canonical, warns = preprocess_sequence(
        "ACGNACGNACGNACGNACGNACGNACGNACGN", cfg
    )
    assert any("Invalid" in w for w in warns)


def test_max_length(cfg):
    with pytest.raises(InvalidSequenceError, match="too long"):
        preprocess_sequence("A" * 1023, cfg)


def test_min_length(cfg):
    with pytest.raises(InvalidSequenceError, match="too short"):
        preprocess_sequence("", cfg)


def test_out_of_domain_warning(cfg):
    _, _, _, warns = preprocess_sequence("ACGU" * 3, cfg)
    assert any("outside trained domain" in w for w in warns)


def test_in_domain_no_warning(cfg):
    _, _, _, warns = preprocess_sequence("ACGU" * 10, cfg)
    domain_warns = [w for w in warns if "outside trained domain" in w]
    assert len(domain_warns) == 0


def test_original_preserved(cfg):
    raw = "  acgt " * 5 + "acgt"
    orig, cleaned, canonical, _ = preprocess_sequence(raw, cfg)
    assert orig == raw
