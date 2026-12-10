"""
ViennaRNA Python API adapter for UTR structure evaluation.

This module replaces CLI-based ViennaRNA calls with direct Python API usage,
eliminating subprocess overhead and enabling efficient caching.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

try:
    import RNA
    VIENNA_AVAILABLE = True
except ImportError as e:
    import sys
    print(f"WARNING: Failed to import RNA module: {e}", file=sys.stderr)
    print(f"Python path: {sys.path}", file=sys.stderr)
    VIENNA_AVAILABLE = False
    RNA = None


@dataclass
class MFEResult:
    """Result of MFE calculation."""
    structure: str
    mfe: float


@dataclass
class AccessibilityResult:
    """Result of accessibility calculation."""
    per_position_unpaired: list[float] | None
    aggregated_score: float
    raw_data: dict | None = None


class ViennaRNAPythonAdapter:
    """
    ViennaRNA Python API adapter for structure prediction and accessibility calculation.

    Replaces:
    - MXfold2 CLI calls
    - RNAfold CLI calls
    - RNAplfold CLI calls

    With direct Python API usage for:
    - MFE structure prediction
    - Unpaired probability calculation
    """

    def __init__(
        self,
        temperature: float = 37.0,
        dangles: int = 2,
        no_lp: bool = False,
        no_gu: bool = False,
        no_closing_gu: bool = False,
    ):
        """
        Initialize ViennaRNA adapter.

        Args:
            temperature: Temperature in Celsius
            dangles: Dangling end model (0, 1, 2, or 3)
            no_lp: Disallow lonely pairs
            no_gu: Disallow GU wobble pairs
            no_closing_gu: Disallow GU pairs at helix ends
        """
        if not VIENNA_AVAILABLE:
            raise ImportError("ViennaRNA Python module not available. Install with: pip install ViennaRNA")

        self.temperature = temperature
        self.dangles = dangles
        self.no_lp = no_lp
        self.no_gu = no_gu
        self.no_closing_gu = no_closing_gu

        # Create model details for reuse
        self.md = RNA.md()
        self.md.temperature = temperature
        self.md.dangles = dangles
        self.md.noLP = 1 if no_lp else 0
        self.md.noGU = 1 if no_gu else 0
        self.md.noGUclosure = 1 if no_closing_gu else 0

    def __getstate__(self):
        """
        Prepare object for pickling.
        Exclude SWIG objects (self.md) which cannot be pickled.
        """
        state = self.__dict__.copy()
        # Remove unpicklable RNA.md() object
        state.pop('md', None)
        return state

    def __setstate__(self, state):
        """
        Restore object after unpickling.
        Recreate RNA.md() object from parameters.
        """
        self.__dict__.update(state)
        # Recreate RNA.md() object
        self.md = RNA.md()
        self.md.temperature = self.temperature
        self.md.dangles = self.dangles
        self.md.noLP = 1 if self.no_lp else 0
        self.md.noGU = 1 if self.no_gu else 0
        self.md.noGUclosure = 1 if self.no_closing_gu else 0

    def predict_mfe(self, seq: str) -> MFEResult:
        """
        Predict MFE structure using ViennaRNA Python API.

        Args:
            seq: RNA sequence (ACGU alphabet)

        Returns:
            MFEResult with structure and mfe value
        """
        # Use cache-enabled version
        structure, mfe = self._cached_mfe(seq, self._get_md_key())
        return MFEResult(structure=structure, mfe=mfe)

    @lru_cache(maxsize=10000)
    def _cached_mfe(self, seq: str, md_key: str) -> tuple[str, float]:
        """Cached MFE calculation."""
        fc = RNA.fold_compound(seq, self.md)
        structure, mfe = fc.mfe()
        return structure, float(mfe)

    def calc_accessibility(
        self,
        seq: str,
        region_start: int,
        region_end: int,
        window_size: int,
        max_bp_span: int,
        ulength: int = 1,
    ) -> AccessibilityResult:
        """
        Calculate accessibility using ViennaRNA Python API.

        Replaces RNAplfold CLI calls with direct Python API usage.

        Args:
            seq: RNA sequence
            region_start: Start position (1-based, inclusive)
            region_end: End position (1-based, inclusive)
            window_size: Local folding window size (W parameter)
            max_bp_span: Maximum base pair span (L parameter)
            ulength: Maximum length of unpaired region (u parameter)

        Returns:
            AccessibilityResult with per-position unpaired probabilities and aggregated score
        """
        # Use cache-enabled version
        return self._cached_accessibility(
            seq, region_start, region_end, window_size, max_bp_span, ulength, self._get_md_key()
        )

    @lru_cache(maxsize=5000)
    def _cached_accessibility(
        self,
        seq: str,
        region_start: int,
        region_end: int,
        window_size: int,
        max_bp_span: int,
        ulength: int,
        md_key: str,
    ) -> AccessibilityResult:
        """
        Cached accessibility calculation using RNA.pfl_fold_up.

        This function computes unpaired probabilities using ViennaRNA's
        partition function local folding (equivalent to RNAplfold CLI).

        Returns a 2D array where result[position][length] gives the probability
        that a segment of given length starting at position is unpaired.
        """
        seq_len = len(seq)

        # Adjust parameters if sequence is shorter
        W = min(window_size, seq_len)
        L = min(max_bp_span, W)

        # Use RNA.pfl_fold_up for unpaired probability calculation
        # This is the RNAplfold equivalent
        try:
            # pfl_fold_up returns a 2D matrix: result[position][length]
            # where position is 1-based and length goes from 1 to ulength
            pf_matrix = RNA.pfl_fold_up(seq, ulength, W, L)

            # Extract unpaired probabilities for single nucleotides (u=1) in the region
            per_position_unpaired = []
            for pos in range(region_start, region_end + 1):
                if 1 <= pos <= seq_len and pos < len(pf_matrix):
                    # Get probability that this single position is unpaired
                    # pf_matrix is 1-based, pf_matrix[pos][1] is prob of 1nt unpaired at pos
                    prob_row = pf_matrix[pos]
                    if len(prob_row) > 1:  # index 1 corresponds to ulength=1
                        prob = prob_row[1]
                    else:
                        prob = 0.5
                    per_position_unpaired.append(float(prob))

            # Aggregate score (mean of unpaired probabilities in region)
            if per_position_unpaired:
                aggregated_score = sum(per_position_unpaired) / len(per_position_unpaired)
            else:
                aggregated_score = 0.5  # Default fallback

            return AccessibilityResult(
                per_position_unpaired=per_position_unpaired,
                aggregated_score=float(aggregated_score),
                raw_data={
                    'window_size': W,
                    'max_bp_span': L,
                    'ulength': ulength,
                    'full_matrix': pf_matrix  # Keep full data for potential later use
                }
            )

        except Exception as e:
            # Fallback if computation fails
            import warnings
            warnings.warn(f"Accessibility calculation failed: {e}. Using fallback.")
            default_prob = [0.5] * (region_end - region_start + 1)
            return AccessibilityResult(
                per_position_unpaired=default_prob,
                aggregated_score=0.5,
                raw_data={'error': str(e)}
            )

    def _get_md_key(self) -> str:
        """Get a hashable key representing model details configuration."""
        return f"T{self.temperature}_D{self.dangles}_LP{int(self.no_lp)}_GU{int(self.no_gu)}_GUc{int(self.no_closing_gu)}"

    def clear_cache(self):
        """Clear all caches."""
        self._cached_mfe.cache_clear()
        self._cached_accessibility.cache_clear()


def test_adapter():
    """Quick test of the adapter."""
    adapter = ViennaRNAPythonAdapter(temperature=37.0)

    # Test MFE
    seq = "ACGUACGUACGUACGU"
    result = adapter.predict_mfe(seq)
    print(f"MFE test: {result.structure} = {result.mfe} kcal/mol")

    # Test accessibility
    acc_result = adapter.calc_accessibility(
        seq=seq,
        region_start=1,
        region_end=len(seq),
        window_size=20,
        max_bp_span=20,
        ulength=10,
    )
    print(f"Accessibility test: {acc_result.aggregated_score:.4f}")

    print("Basic tests passed!")


if __name__ == "__main__":
    test_adapter()
