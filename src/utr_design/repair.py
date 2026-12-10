# Repair operators for constraint handling
from __future__ import annotations

import random

NUCLEOTIDES = ("A", "C", "G", "U")


def _has_forbidden_motif(seq: str, forbidden_motifs: tuple[str, ...]) -> bool:
    return any(m in seq for m in forbidden_motifs if m)


def _has_long_homopolymer(seq: str, max_run: int) -> bool:
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            if run > max_run:
                return True
        else:
            run = 1
    return False


def _has_forbidden_alt(
    seq: str, forbidden_alts: dict[int, frozenset[str]] | None,
) -> bool:
    if not forbidden_alts:
        return False
    return any(seq[pos] in bases for pos, bases in forbidden_alts.items())


def repair_forbidden_alts(
    seq: str,
    forbidden_alts: dict[int, frozenset[str]] | None,
    rng: random.Random | None = None,
) -> str:
    """Replace bases that match a position-specific forbidden set.

    ``forbidden_alts`` maps a 0-based sequence index to the set of bases that
    must not appear there. A position may forbid more than one base, so the
    replacement is drawn from the bases that are allowed at that position -- not
    merely from "the other three".

    Must be run inside the :func:`repair_sequence` convergence loop: the
    replacement is random, so it can itself introduce a forbidden motif or
    over-long homopolymer that the other repair steps have to clear.
    """
    if not forbidden_alts:
        return seq
    if rng is None:
        rng = random.Random()
    s = list(seq)
    for pos, bases in forbidden_alts.items():
        if pos >= len(s):
            raise IndexError(
                f"forbidden ALT position {pos} is outside the sequence "
                f"(length {len(s)}); such an entry could never be enforced"
            )
        if s[pos] not in bases:
            continue
        allowed = [b for b in NUCLEOTIDES if b not in bases]
        if not allowed:
            raise ValueError(
                f"every base is forbidden at position {pos}; no repair is possible"
            )
        s[pos] = rng.choice(allowed)
    return "".join(s)


def repair_sequence(
    seq: str,
    forbidden_motifs: tuple[str, ...] = ("AUG",),
    max_homopolymer_run: int = 5,
    forbidden_alts: dict[int, frozenset[str]] | None = None,
    rng: random.Random | None = None,
    _max_iterations: int = 20,
) -> str:
    if rng is None:
        rng = random.Random()
    for _ in range(_max_iterations):
        seq = _break_forbidden_motifs(seq, forbidden_motifs, rng, forbidden_alts)
        seq = _break_homopolymers(seq, max_homopolymer_run, rng, forbidden_alts)
        seq = repair_forbidden_alts(seq, forbidden_alts, rng)
        if (not _has_forbidden_motif(seq, forbidden_motifs)
                and not _has_long_homopolymer(seq, max_homopolymer_run)
                and not _has_forbidden_alt(seq, forbidden_alts)):
            return seq
    raise RuntimeError(
        f"repair_sequence failed to converge after {_max_iterations} iterations"
    )


def _substitutions_at(
    pos: int,
    current: str,
    forbidden_alts: dict[int, frozenset[str]] | None,
) -> list[str]:
    """Bases that may replace ``current`` at ``pos``.

    Excludes bases forbidden at that position, so the motif and homopolymer
    breakers cannot pick a base that forbidden-ALT repair will immediately undo.
    With no forbidden ALTs this is the plain "any of the other three".
    """
    if not forbidden_alts:
        return [x for x in NUCLEOTIDES if x != current]
    banned = forbidden_alts.get(pos, frozenset())
    return [x for x in NUCLEOTIDES if x != current and x not in banned]


def _break_forbidden_motifs(
    seq: str,
    forbidden_motifs: tuple[str, ...],
    rng: random.Random,
    forbidden_alts: dict[int, frozenset[str]] | None = None,
) -> str:
    s = list(seq)
    for motif in forbidden_motifs:
        if not motif:
            continue
        middle = len(motif) // 2
        # Middle base first (the historical choice), then the rest. A position
        # whose every alternative is forbidden cannot be used to break the motif:
        # mutating it would be reverted by forbidden-ALT repair on the same pass,
        # and the two rules would ping-pong until the iteration budget ran out.
        offsets = [middle] + [o for o in range(len(motif)) if o != middle]
        while motif in "".join(s):
            idx = "".join(s).find(motif)
            for offset in offsets:
                pos = idx + offset
                candidates = _substitutions_at(pos, s[pos], forbidden_alts)
                if candidates:
                    s[pos] = rng.choice(candidates)
                    break
            else:
                raise RuntimeError(
                    f"cannot break forbidden motif '{motif}' at position {idx}: "
                    f"every position in it is pinned by a forbidden-ALT rule"
                )
    return "".join(s)


def _break_homopolymers(
    seq: str,
    max_homopolymer_run: int,
    rng: random.Random,
    forbidden_alts: dict[int, frozenset[str]] | None = None,
) -> str:
    s = list(seq)
    run = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            run += 1
            if run > max_homopolymer_run:
                candidates = _substitutions_at(i, s[i], forbidden_alts)
                pos = i
                if not candidates:
                    # Position i is pinned; break the run at its predecessor,
                    # which is inside the same run and equally effective.
                    pos = i - 1
                    candidates = _substitutions_at(pos, s[pos], forbidden_alts)
                if candidates:
                    s[pos] = rng.choice(candidates)
                    run = 1
        else:
            run = 1
    return "".join(s)


def apply_fixed_motifs(
    seq: str,
    fixed_motifs: tuple,  # tuple[FixedMotif, ...]
    fixed_suffix: str = "",
) -> str:
    """
    Apply fixed motifs and fixed suffix to a sequence.

    This function overwrites specific positions in the sequence with
    the fixed motifs and suffix. It should be called after mutation/crossover
    to ensure fixed regions are preserved.

    Args:
        seq: The sequence to modify
        fixed_motifs: Tuple of FixedMotif objects
        fixed_suffix: Fixed suffix string (applied at the end)

    Returns:
        Modified sequence with fixed regions applied
    """
    s = list(seq)
    seq_length = len(seq)

    # Apply each fixed motif
    for motif_obj in fixed_motifs:
        start_pos = motif_obj.get_start_position(seq_length)
        motif_seq = motif_obj.motif.upper()

        # Overwrite the sequence at the specified position
        for i, nucleotide in enumerate(motif_seq):
            if start_pos + i < seq_length:
                s[start_pos + i] = nucleotide

    # Apply fixed suffix at the end
    if fixed_suffix:
        suffix_upper = fixed_suffix.upper()
        suffix_start = seq_length - len(suffix_upper)
        for i, nucleotide in enumerate(suffix_upper):
            if suffix_start + i >= 0 and suffix_start + i < seq_length:
                s[suffix_start + i] = nucleotide

    return "".join(s)
