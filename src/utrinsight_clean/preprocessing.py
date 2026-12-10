from __future__ import annotations

import logging
from typing import List, Tuple

from utrinsight_clean import InvalidSequenceError
from utrinsight_clean.alphabet import contains_invalid_chars, detect_mixed_tu
from utrinsight_clean.config import PreprocessingConfig

logger = logging.getLogger("utrinsight_clean")

WHITESPACE_CHARS = frozenset(" \t\n\r")


def preprocess_sequence(
    raw_sequence: str,
    config: PreprocessingConfig,
) -> Tuple[str, str, str, List[str]]:
    warnings_list: List[str] = []
    original = raw_sequence

    cleaned = raw_sequence
    if config.strip_whitespace:
        cleaned = "".join(ch for ch in cleaned if ch not in WHITESPACE_CHARS)
    if config.uppercase:
        cleaned = cleaned.upper()

    if detect_mixed_tu(cleaned):
        if not config.allow_mixed_t_u:
            raise InvalidSequenceError(
                f"Sequence contains both T and U: {cleaned[:30]}..."
            )
        warnings_list.append("Mixed T/U in sequence")

    invalid = contains_invalid_chars(cleaned, frozenset("ACGTU"))
    if invalid:
        msg = f"Invalid characters {sorted(invalid)} in sequence: {cleaned[:30]}..."
        if config.invalid_sequence_action == "error":
            raise InvalidSequenceError(msg)
        elif config.invalid_sequence_action == "warn":
            warnings_list.append(msg)
        else:
            warnings_list.append(f"Skipped: {msg}")
            return original, cleaned, "", warnings_list

    canonical = cleaned
    if config.replace_t_with_u:
        canonical = canonical.replace("T", "U")

    seq_len = len(canonical)
    if seq_len < config.min_length:
        raise InvalidSequenceError(
            f"Sequence too short: {seq_len} < {config.min_length}"
        )
    if seq_len > config.max_length:
        raise InvalidSequenceError(
            f"Sequence too long: {seq_len} > {config.max_length}"
        )

    if seq_len < config.trained_domain_min_length or seq_len > config.trained_domain_max_length:
        action = config.length_out_of_domain_action
        msg = (
            f"Sequence length {seq_len} outside trained domain "
            f"[{config.trained_domain_min_length}, {config.trained_domain_max_length}]"
        )
        if action == "warn":
            warnings_list.append(msg)
        elif action == "error":
            raise InvalidSequenceError(msg)

    return original, cleaned, canonical, warnings_list
