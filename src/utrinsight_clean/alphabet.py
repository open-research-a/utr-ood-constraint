from __future__ import annotations

VALID_DNA_RNA: frozenset = frozenset("ACGTUacgtu")
AMBIGUOUS_BASES: frozenset = frozenset("NRYSWKMBDHVnryswkmbdhv")


def validate_sequence(seq: str, allowed: frozenset = VALID_DNA_RNA) -> tuple:
    invalid = set()
    for ch in seq:
        if ch not in allowed:
            invalid.add(ch)
    if invalid:
        return False, f"Invalid characters: {sorted(invalid)}"
    return True, ""


def detect_mixed_tu(seq: str) -> bool:
    upper = seq.upper()
    return "T" in upper and "U" in upper


def contains_invalid_chars(seq: str, allowed: frozenset = VALID_DNA_RNA) -> set:
    return {ch for ch in seq if ch not in allowed}
