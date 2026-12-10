# Adapters for the MRL predictor (clean-room UTR-Insight) and ViennaRNA
from __future__ import annotations

import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import numpy as np

from .profiling import profile_section, PerformanceTracker


@dataclass
class StructureResult:
    mfe: float
    accessibility: float


class CleanRoomUTRInsightAdapter:
    """MRL predictor backed by the clean-room utrinsight_clean package."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        **_ignored,
    ) -> None:
        self.device = device
        self.model = None

        if model_path:
            # load_pretrained assumes the published artifact's bare state_dict.
            # Checkpoints written by utrinsight_clean training carry their own
            # resolved config and need Predictor.from_checkpoint instead, so the
            # format is decided by the file's contents.
            from .ood_encoder_clean import load_clean_predictor

            self.model = load_clean_predictor(
                model_path, device if torch.cuda.is_available() else "cpu"
            )

    def predict_translation_scores(
        self, seqs: list[str], batch_size: int = 32
    ) -> list[float]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Provide model_path in __init__.")

        with profile_section("CleanRoom prediction", count=len(seqs)):
            dna_seqs = [s.replace("U", "T") for s in seqs]
            scores = self.model.predict_scores(dna_seqs, batch_size=batch_size)
        return scores.tolist()

    def predict_with_embeddings(
        self, seqs: list[str], batch_size: int = 32
    ) -> tuple[list[float], "np.ndarray"]:
        import numpy as np

        if self.model is None:
            raise RuntimeError("Model not loaded. Provide model_path in __init__.")

        dna_seqs = [s.replace("U", "T") for s in seqs]
        scores = self.model.predict_scores(dna_seqs, batch_size=batch_size)
        emb_df = self.model.embed_sequences(dna_seqs, batch_size=batch_size, layer="pooled")
        embeddings = np.stack(emb_df["embedding"].values).astype(np.float32)
        return scores.tolist(), embeddings



# ``UTRInsightAdapter`` is the clean-room implementation: the adapter that loaded
# the original authors' code from a vendored fork is absent (that fork states no
# licence and is not redistributable), and every run reproduced here used the
# clean-room path.
UTRInsightAdapter = CleanRoomUTRInsightAdapter


class ViennaRNAAdapter:
    """
    Adapter for ViennaRNA structure evaluation.

    Supports two modes:
    - CLI mode: subprocess calls to MXfold2/RNAfold/RNAplfold (legacy)
    - Python API mode: direct ViennaRNA Python API calls (recommended)
    """

    def __init__(
        self,
        config,  # AppConfig
        temperature: float = 37.0,
        use_mxfold2: bool = True,
        use_python_api: bool = True,  # Use Python API by default for better performance
    ) -> None:
        self.config = config
        self.temperature = temperature
        self.use_mxfold2 = use_mxfold2
        self.use_python_api = use_python_api

        # Performance trackers for debug mode
        self._mfe_tracker = PerformanceTracker("MFE computation")
        self._accessibility_tracker = PerformanceTracker("Accessibility computation")

        # Initialize Python API adapter if enabled
        if use_python_api:
            from .vienna_python_adapter import ViennaRNAPythonAdapter
            self._python_adapter = ViennaRNAPythonAdapter(
                temperature=temperature,
                dangles=2,  # Standard dangles model
                no_lp=False,
                no_gu=False,
                no_closing_gu=False,
            )
        else:
            self._python_adapter = None

    def batch_evaluate_structure(
        self,
        seqs: list[str],
        local_window_size: int,
        accessibility_window_size: int,
    ) -> list[StructureResult]:
        """
        Evaluate RNA structure for a batch of sequences.

        Args:
            seqs: List of RNA sequences (AGCU alphabet)
            local_window_size: Window size for local MFE (from 3' end)
            accessibility_window_size: Window size for accessibility

        Returns:
            List of StructureResult objects
        """
        with profile_section("ViennaRNA evaluation", count=len(seqs)):
            if self.use_python_api and self._python_adapter:
                # Use Python API (much faster, no subprocess/tempfile overhead)
                with self._accessibility_tracker.track(count=len(seqs)):
                    accessibility_scores = self._batch_accessibility_python_api(seqs, accessibility_window_size)

                with self._mfe_tracker.track(count=len(seqs)):
                    mfe_scores = self._batch_mfe_python_api(seqs, local_window_size)

            else:
                # Use CLI subprocess calls (legacy mode)
                # Batch accessibility calculation (much faster - single RNAplfold call)
                with self._accessibility_tracker.track(count=len(seqs)):
                    accessibility_scores = self._batch_rnaplfold_accessibility(seqs, accessibility_window_size)

                # MFE calculation in parallel (each uses independent tmpdir, no I/O conflict)
                # Using 4 workers provides good balance (3.2x speedup on 10 sequences)
                with self._mfe_tracker.track(count=len(seqs)):
                    mfe_scores = self._parallel_compute_mfe(seqs, local_window_size, max_workers=4)

            # Combine results
            results = [
                StructureResult(mfe=mfe, accessibility=acc)
                for mfe, acc in zip(mfe_scores, accessibility_scores)
            ]

            # Report detailed statistics
            self._mfe_tracker.report()
            self._accessibility_tracker.report()

        return results

    def _batch_mfe_python_api(self, seqs: list[str], window_size: int) -> list[float]:
        """
        Batch MFE calculation using Python API with caching.

        Args:
            seqs: List of RNA sequences
            window_size: Window size from 3' end

        Returns:
            List of MFE values
        """
        mfe_scores = []
        for seq in seqs:
            # Extract window sequence
            window_seq = seq[-window_size:] if len(seq) > window_size else seq
            # Use Python API (benefits from LRU cache)
            result = self._python_adapter.predict_mfe(window_seq)
            mfe_scores.append(result.mfe)
        return mfe_scores

    def _batch_accessibility_python_api(self, seqs: list[str], window_size: int) -> list[float]:
        """
        Batch accessibility calculation using Python API with caching.

        Args:
            seqs: List of RNA sequences
            window_size: Window size for accessibility evaluation

        Returns:
            List of accessibility scores
        """
        accessibility_scores = []

        # Get CDS and window parameters from config
        cds_seq = getattr(self.config.objectives, 'cds_seq', '')
        W = getattr(self.config.objectives, 'rnaplfold_window', 120)
        L = getattr(self.config.objectives, 'rnaplfold_max_span', 120)
        u = getattr(self.config.objectives, 'rnaplfold_max_unpaired', 30)

        for seq in seqs:
            if cds_seq:
                # Context-aware: evaluate around UTR-CDS junction
                full_seq = seq + cds_seq
                window_up = getattr(self.config.objectives, 'accessibility_window_up', 15)
                window_down = getattr(self.config.objectives, 'accessibility_window_down', 15)
                eval_start = max(1, len(seq) - window_up + 1)
                eval_end = min(len(full_seq), len(seq) + window_down)
                target_seq = full_seq
            else:
                # Evaluate 3' end of UTR
                eval_start = max(1, len(seq) - window_size + 1)
                eval_end = len(seq)
                target_seq = seq

            # Use Python API (benefits from LRU cache)
            result = self._python_adapter.calc_accessibility(
                seq=target_seq,
                region_start=eval_start,
                region_end=eval_end,
                window_size=W,
                max_bp_span=L,
                ulength=u,
            )
            accessibility_scores.append(result.aggregated_score)

        return accessibility_scores

    def _parallel_compute_mfe(self, seqs: list[str], window_size: int, max_workers: int = 4) -> list[float]:
        """
        Compute MFE for multiple sequences in parallel using ThreadPoolExecutor.

        Each thread uses its own TemporaryDirectory, so there's no file I/O conflict.
        subprocess.run() releases the GIL during I/O wait, making threading effective.

        Args:
            seqs: List of RNA sequences
            window_size: Window size from 3' end
            max_workers: Maximum number of parallel threads (default: 4)

        Returns:
            List of MFE values (one per sequence)
        """
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(self._compute_local_mfe, seq, window_size)
                for seq in seqs
            ]
            mfe_scores = [future.result() for future in futures]
        return mfe_scores

    def _compute_local_mfe(self, seq: str, window_size: int) -> float:
        """
        Compute local MFE for 3' end window.

        Strategy: MXfold2 → RNAeval (fallback to RNAfold).

        Args:
            seq: Full RNA sequence
            window_size: Window size from 3' end

        Returns:
            MFE in kcal/mol (negative = more stable)
        """
        window_seq = seq[-window_size:] if len(seq) > window_size else seq

        if self.use_mxfold2:
            try:
                return self._mxfold2_rnaeval(window_seq)
            except Exception:
                return self._rnafold_mfe(window_seq)
        else:
            return self._rnafold_mfe(window_seq)

    def _mxfold2_rnaeval(self, seq: str) -> float:
        """
        MXfold2 structure prediction + RNAeval MFE calculation.

        Args:
            seq: RNA sequence

        Returns:
            MFE in kcal/mol
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            fasta_path = tmpdir / "input.fa"
            with open(fasta_path, 'w') as f:
                f.write(f">seq\n{seq}\n")

            # Run MXfold2 using conda run to use mxfold2 environment
            # This is necessary because mxfold2 is installed in a separate conda env
            result = subprocess.run(
                ["conda", "run", "-n", "mxfold2", "mxfold2", "predict", str(fasta_path)],
                capture_output=True,
                text=True,
                cwd=tmpdir,
            )
            if result.returncode != 0:
                raise RuntimeError(f"MXfold2 failed: {result.stderr}")

            # Parse structure (line 3, remove energy suffix)
            lines = [l.strip() for l in result.stdout.splitlines() if l.strip()]
            if len(lines) < 3:
                raise ValueError("MXfold2 output incomplete")
            structure = lines[2].split()[0]

            # Write RNAeval input
            rnaeval_input = tmpdir / "rnaeval.fa"
            with open(rnaeval_input, 'w') as f:
                f.write(f">seq\n{seq}\n{structure}\n")

            # Run RNAeval
            result = subprocess.run(
                ["RNAeval", "-T", str(self.temperature)],
                stdin=open(rnaeval_input),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"RNAeval failed: {result.stderr}")

            # Parse MFE
            for line in result.stdout.splitlines():
                match = re.search(r'\(\s*(-?\d+\.?\d*)\s*\)', line)
                if match:
                    return float(match.group(1))

            raise ValueError("Could not parse RNAeval output")

    def _rnafold_mfe(self, seq: str) -> float:
        """
        Fallback: RNAfold MFE calculation.

        Args:
            seq: RNA sequence

        Returns:
            MFE in kcal/mol
        """
        result = subprocess.run(
            ["RNAfold", "-T", str(self.temperature), "--noPS"],
            input=seq,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"RNAfold failed: {result.stderr}")

        # Parse MFE
        for line in result.stdout.splitlines():
            match = re.search(r'\(\s*(-?\d+\.?\d*)\s*\)', line)
            if match:
                return float(match.group(1))

        raise ValueError("Could not parse RNAfold output")

    def _compute_accessibility(self, seq: str, window_size: int) -> float:
        """
        Compute accessibility using RNAplfold unpaired probabilities.

        Strategy: Run RNAplfold on sequence, parse lunp file,
        compute mean single-nucleotide unpaired probability at 3' end.

        Args:
            seq: Full sequence
            window_size: Window from 3' end

        Returns:
            Accessibility score (0-1, higher = more accessible)
        """
        try:
            return self._rnaplfold_accessibility(seq, window_size)
        except Exception as e:
            raise RuntimeError(
                f"RNAplfold accessibility computation failed for sequence "
                f"(length={len(seq)}): {e}"
            ) from e

    def _rnaplfold_accessibility(self, seq: str, window_size: int) -> float:
        """
        Run RNAplfold and compute mean unpaired probability around start codon.

        If CDS is provided in config, concatenates UTR + CDS and evaluates
        accessibility around the translation start site (UTR-CDS junction).
        Otherwise, evaluates accessibility at 3' end of UTR.

        Args:
            seq: UTR RNA sequence
            window_size: Window from 3' end (used when no CDS provided)

        Returns:
            Mean unpaired probability (l=1) in the evaluation window
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Get CDS sequence from config
            cds_seq = getattr(self.config.objectives, 'cds_seq', '')

            # Concatenate UTR + CDS if CDS is provided
            if cds_seq:
                full_seq = seq + cds_seq
                # Evaluation window is around UTR-CDS junction (translation start site)
                window_up = getattr(self.config.objectives, 'accessibility_window_up', 15)
                window_down = getattr(self.config.objectives, 'accessibility_window_down', 15)
                # Start codon is at position len(seq) (1-based: len(seq)+1)
                eval_start = max(1, len(seq) - window_up + 1)  # 1-based
                eval_end = min(len(full_seq), len(seq) + window_down)  # 1-based
            else:
                # No CDS: evaluate 3' end of UTR
                full_seq = seq
                eval_start = max(1, len(seq) - window_size + 1)  # 1-based
                eval_end = len(seq)  # 1-based

            # Write FASTA input
            fasta_path = tmpdir_path / "seq.fa"
            with open(fasta_path, 'w') as f:
                f.write(f">seq\n{full_seq}\n")

            # Get RNAplfold parameters from config (matching compute_rna_accessibility.py)
            W = getattr(self.config.objectives, 'rnaplfold_window', 120)
            L = getattr(self.config.objectives, 'rnaplfold_max_span', 120)
            u = getattr(self.config.objectives, 'rnaplfold_max_unpaired', 30)

            # Adjust if sequence is shorter
            seq_len = len(full_seq)
            W = min(W, seq_len)
            L = min(L, W)

            # Run RNAplfold
            cmd = [
                'RNAplfold',
                '-W', str(W),
                '-L', str(L),
                '-u', str(u),
                '-T', str(self.temperature),
                '--id-prefix', 'seq'
            ]

            result = subprocess.run(
                cmd,
                stdin=open(fasta_path),
                cwd=tmpdir_path,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise RuntimeError(f"RNAplfold failed: {result.stderr}")

            # Find lunp file
            lunp_files = list(tmpdir_path.glob("seq_*_lunp"))
            if not lunp_files:
                # Try without sequence counter
                lunp_file = tmpdir_path / "seq_lunp"
                if not lunp_file.exists():
                    raise FileNotFoundError("RNAplfold output file not found")
            else:
                lunp_file = lunp_files[0]

            # Parse lunp file and compute mean unpaired probability
            # Now using custom range instead of just 3' end
            result = self._parse_lunp_and_compute_mean_range(
                lunp_file, eval_start, eval_end
            )

            # Clean up PostScript files (RNAplfold may generate them)
            for ps_file in tmpdir_path.glob("*.ps"):
                ps_file.unlink()

            return result

    def _batch_rnaplfold_accessibility(self, seqs: list[str], window_size: int) -> list[float]:
        """
        Run RNAplfold on multiple sequences in a single batch call.

        This is much faster than calling RNAplfold individually for each sequence,
        as it reduces subprocess overhead and file I/O operations.

        Args:
            seqs: List of UTR RNA sequences
            window_size: Window size for accessibility

        Returns:
            List of accessibility scores (one per sequence)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Get CDS sequence from config
            cds_seq = getattr(self.config.objectives, 'cds_seq', '')

            # Prepare sequences (with CDS if provided)
            full_seqs = []
            eval_ranges = []  # (start, end) for each sequence

            for seq in seqs:
                if cds_seq:
                    full_seq = seq + cds_seq
                    # Evaluation window around UTR-CDS junction
                    window_up = getattr(self.config.objectives, 'accessibility_window_up', 15)
                    window_down = getattr(self.config.objectives, 'accessibility_window_down', 15)
                    eval_start = max(1, len(seq) - window_up + 1)
                    eval_end = min(len(full_seq), len(seq) + window_down)
                else:
                    full_seq = seq
                    eval_start = max(1, len(seq) - window_size + 1)
                    eval_end = len(seq)

                full_seqs.append(full_seq)
                eval_ranges.append((eval_start, eval_end))

            # Write all sequences to a single FASTA file
            fasta_path = tmpdir_path / "batch.fa"
            with open(fasta_path, 'w') as f:
                for i, full_seq in enumerate(full_seqs):
                    f.write(f">seq{i}\n{full_seq}\n")

            # Get RNAplfold parameters
            W = getattr(self.config.objectives, 'rnaplfold_window', 120)
            L = getattr(self.config.objectives, 'rnaplfold_max_span', 120)
            u = getattr(self.config.objectives, 'rnaplfold_max_unpaired', 30)

            # Adjust parameters for shortest sequence
            min_len = min(len(s) for s in full_seqs)
            W = min(W, min_len)
            L = min(L, W)

            # Run RNAplfold once for all sequences
            cmd = [
                'RNAplfold',
                '-W', str(W),
                '-L', str(L),
                '-u', str(u),
                '-T', str(self.temperature),
                '--id-prefix', 'seq'
            ]

            result = subprocess.run(
                cmd,
                stdin=open(fasta_path),
                cwd=tmpdir_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )

            if result.returncode != 0:
                raise RuntimeError(f"RNAplfold failed: {result.stderr}")

            # Parse output files for each sequence
            accessibility_scores = []
            for i, (eval_start, eval_end) in enumerate(eval_ranges):
                # RNAplfold creates seq_0001_lunp, seq_0002_lunp, etc.
                lunp_file = tmpdir_path / f"seq_{i+1:04d}_lunp"

                if not lunp_file.exists():
                    raise FileNotFoundError(f"RNAplfold output file not found: {lunp_file}")

                # Parse lunp file for this sequence
                acc = self._parse_lunp_and_compute_mean_range(lunp_file, eval_start, eval_end)
                accessibility_scores.append(acc)

            # Clean up PostScript files
            for ps_file in tmpdir_path.glob("*.ps"):
                ps_file.unlink()

            return accessibility_scores

    def _parse_lunp_and_compute_mean(
        self, lunp_path: Path, seq_len: int, window_size: int
    ) -> float:
        """
        Parse RNAplfold lunp file and compute mean unpaired probability.

        Args:
            lunp_path: Path to *_lunp file
            seq_len: Sequence length
            window_size: Window size from 3' end

        Returns:
            Mean unpaired probability (l=1) in the window
        """
        # Read file, skip comments
        with open(lunp_path) as f:
            lines = [line for line in f if not line.startswith('#')]

        if not lines:
            raise ValueError("Empty lunp file")

        # Parse header
        header = lines[0].strip().split('\t')

        # First column is position index, second column (or 'l=1') is l=1 probabilities
        # Find index of l=1 column
        l1_col_idx = None
        for idx, col in enumerate(header):
            if idx == 0:
                continue  # Skip position column
            if col in ['l=1', '1']:
                l1_col_idx = idx
                break

        if l1_col_idx is None:
            # Default: assume second column is l=1
            l1_col_idx = 1

        # Parse data lines
        values = []
        start_pos = max(1, seq_len - window_size + 1)  # 1-based

        for line in lines[1:]:
            parts = line.strip().split('\t')
            if len(parts) <= l1_col_idx:
                continue

            pos = int(parts[0])  # 1-based position
            if pos < start_pos:
                continue

            prob_str = parts[l1_col_idx]
            if prob_str != 'NA':
                try:
                    prob = float(prob_str)
                    values.append(prob)
                except ValueError:
                    pass

        if not values:
            raise ValueError("No valid unpaired probabilities found")

        return sum(values) / len(values)

    def _parse_lunp_and_compute_mean_range(
        self, lunp_path: Path, start_pos: int, end_pos: int
    ) -> float:
        """
        Parse RNAplfold lunp file and compute mean unpaired probability in specified range.

        Args:
            lunp_path: Path to *_lunp file
            start_pos: Start position (1-based, inclusive)
            end_pos: End position (1-based, inclusive)

        Returns:
            Mean unpaired probability (l=1) in the specified range
        """
        # Read file, skip comments
        with open(lunp_path) as f:
            lines = [line for line in f if not line.startswith('#')]

        if not lines:
            raise ValueError("Empty lunp file")

        # Parse header
        header = lines[0].strip().split('\t')

        # Find index of l=1 column
        l1_col_idx = None
        for idx, col in enumerate(header):
            if idx == 0:
                continue  # Skip position column
            if col in ['l=1', '1']:
                l1_col_idx = idx
                break

        if l1_col_idx is None:
            # Default: assume second column is l=1
            l1_col_idx = 1

        # Parse data lines
        values = []

        for line in lines[1:]:
            parts = line.strip().split('\t')
            if len(parts) <= l1_col_idx:
                continue

            pos = int(parts[0])  # 1-based position
            if pos < start_pos or pos > end_pos:
                continue

            prob_str = parts[l1_col_idx]
            if prob_str != 'NA':
                try:
                    prob = float(prob_str)
                    values.append(prob)
                except ValueError:
                    pass

        if not values:
            raise ValueError(f"No valid unpaired probabilities found in range [{start_pos}, {end_pos}]")

        return sum(values) / len(values)


class SimilarityAdapter:
    """
    Similarity adapter with position-aligned identity and band scoring.
    """

    def __init__(
        self,
        reference_seq: str | None = None,
        mode: str = "max_identity",
        target_band_min: float = 0.70,
        target_band_max: float = 0.90,
    ) -> None:
        self.reference_seq = reference_seq
        self.mode = mode
        self.target_band_min = target_band_min
        self.target_band_max = target_band_max

    def batch_raw_identity(self, seqs: list[str]) -> list[float]:
        """
        Compute raw position-aligned identity scores (no band scoring).

        Args:
            seqs: List of candidate sequences

        Returns:
            List of identity scores (0-1)
        """
        if self.reference_seq is None:
            return [0.0] * len(seqs)
        return [self._compute_identity(s, self.reference_seq) for s in seqs]

    def batch_similarity(self, seqs: list[str]) -> list[float]:
        """
        Compute similarity scores.

        Args:
            seqs: List of candidate sequences

        Returns:
            List of similarity scores (0-1, higher = better)
        """
        if self.reference_seq is None:
            return [0.5] * len(seqs)

        if self.mode == "max_identity":
            return [self._band_distance_score(s) for s in seqs]
        else:
            raise NotImplementedError(f"Mode '{self.mode}' not implemented")

    def _band_distance_score(self, seq: str) -> float:
        """
        Band distance scoring.

        Scoring:
        - band_min <= identity <= band_max: score = 1.0
        - identity < band_min: linear penalty
        - identity > band_max: linear penalty

        Args:
            seq: Candidate sequence

        Returns:
            Band score (0-1)
        """
        identity = self._compute_identity(seq, self.reference_seq)

        if self.target_band_min <= identity <= self.target_band_max:
            return 1.0
        elif identity < self.target_band_min:
            distance = self.target_band_min - identity
            penalty = distance / self.target_band_min
            return max(0.0, 1.0 - penalty)
        else:
            distance = identity - self.target_band_max
            max_distance = 1.0 - self.target_band_max
            penalty = distance / max_distance
            return max(0.0, 1.0 - penalty)

    def _compute_identity(self, seq1: str, seq2: str) -> float:
        """
        Position-aligned identity.

        Args:
            seq1: Candidate sequence
            seq2: Reference sequence

        Returns:
            Identity (0-1)
        """
        min_len = min(len(seq1), len(seq2))
        if min_len == 0:
            return 0.0
        matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
        return matches / min_len


class EmbeddingDistanceAdapter:
    """Compute UTR-Insight embedding distance between candidate and reference sequences.

    Shares the already-loaded UTRInsightAdapter model to extract embeddings via
    ``predict_with_embeddings()`` (single forward pass for scores + embeddings).
    Reference embedding is computed once at construction and cached.

    Distance metrics:
      - "cosine"    : 1 - cosine_similarity  (range [0, 2]; 0 = identical direction)
      - "euclidean" : L2 norm of (emb_candidate - emb_reference)
    """

    def __init__(
        self,
        utr_adapter: UTRInsightAdapter,
        reference_seq: str,
        distance_metric: str = "cosine",
    ) -> None:
        import numpy as np

        if utr_adapter is None or utr_adapter.model is None:
            raise RuntimeError(
                "EmbeddingDistanceAdapter requires a loaded UTRInsightAdapter model."
            )
        if distance_metric not in ("cosine", "euclidean"):
            raise ValueError(f"distance_metric must be 'cosine' or 'euclidean', got '{distance_metric}'")

        self.utr_adapter = utr_adapter
        self.distance_metric = distance_metric

        # Cache reference embedding (single sequence, shape (embed_dim,))
        _, ref_emb = utr_adapter.predict_with_embeddings([reference_seq])
        self._ref_emb: np.ndarray = ref_emb[0]  # (embed_dim,)
        if distance_metric == "cosine":
            norm = np.linalg.norm(self._ref_emb)
            self._ref_emb_norm: np.ndarray = self._ref_emb / (norm + 1e-12)

    def compute_distances(self, embeddings: "np.ndarray") -> "np.ndarray":
        """Compute distances from pre-computed candidate embeddings to the reference.

        Args:
            embeddings: (N, embed_dim) float32 array from predict_with_embeddings()

        Returns:
            (N,) float32 array of distances
        """
        import numpy as np

        if self.distance_metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            emb_norm = embeddings / (norms + 1e-12)
            cosine_sim = emb_norm @ self._ref_emb_norm  # (N,)
            return (1.0 - cosine_sim).astype(np.float32)
        else:  # euclidean
            diff = embeddings - self._ref_emb[np.newaxis, :]
            return np.linalg.norm(diff, axis=1).astype(np.float32)
