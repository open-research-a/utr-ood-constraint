# Custom pymoo operators for sequence optimization
from __future__ import annotations

import random

import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling

from .config import AppConfig
from .repair import repair_sequence, apply_fixed_motifs

BASES = np.array(["A", "C", "G", "U"])
BASE_TO_INT = {b: i for i, b in enumerate(BASES)}
INT_TO_BASE = {i: b for i, b in enumerate(BASES)}


def int_array_to_seq(x: np.ndarray, fixed_suffix: str = "") -> str:
    return "".join(INT_TO_BASE[int(v)] for v in x.tolist()) + fixed_suffix


def seq_to_int_array(seq: str) -> np.ndarray:
    return np.asarray([BASE_TO_INT[ch] for ch in seq], dtype=int)


class UTRSampling(Sampling):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config

    def _do(self, problem, n_samples, **kwargs):
        n_var = problem.n_var
        X = np.random.randint(0, 4, size=(n_samples, n_var), dtype=int)
        return X


class UTRCrossover(Crossover):
    """Original single-point crossover operator (kept for backward compatibility)."""
    def __init__(self, prob: float = 0.9) -> None:
        super().__init__(2, 2)
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.full_like(X, -1)

        for i in range(n_matings):
            p1 = X[0, i].copy()
            p2 = X[1, i].copy()

            if np.random.rand() < self.prob:
                cx = np.random.randint(1, n_var)
                c1 = np.concatenate([p1[:cx], p2[cx:]])
                c2 = np.concatenate([p2[:cx], p1[cx:]])
            else:
                c1, c2 = p1, p2

            Y[0, i, :] = c1
            Y[1, i, :] = c2

        return Y


class UTRCrossoverImproved(Crossover):
    """
    Improved crossover operator with multiple strategies.

    Supports three modes:
    - "single": Single-point crossover (original)
    - "two_point": Two-point crossover (more diverse offspring)
    - "uniform": Uniform crossover (fine-grained mixing)
    - "adaptive": Alternates between two_point and uniform by generation
    """
    def __init__(self, prob: float = 0.9, mode: str = "adaptive") -> None:
        super().__init__(2, 2)
        self.prob = prob
        self.mode = mode
        self.generation = 0

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.full_like(X, -1)

        for i in range(n_matings):
            p1 = X[0, i].copy()
            p2 = X[1, i].copy()

            if np.random.rand() < self.prob:
                # Determine crossover type
                if self.mode == "single":
                    # Single-point crossover
                    cx = np.random.randint(1, n_var)
                    c1 = np.concatenate([p1[:cx], p2[cx:]])
                    c2 = np.concatenate([p2[:cx], p1[cx:]])
                elif self.mode == "two_point":
                    # Two-point crossover
                    if n_var > 2:
                        points = np.sort(np.random.choice(n_var - 1, size=2, replace=False) + 1)
                        c1 = np.concatenate([p1[:points[0]], p2[points[0]:points[1]], p1[points[1]:]])
                        c2 = np.concatenate([p2[:points[0]], p1[points[0]:points[1]], p2[points[1]:]])
                    else:
                        # Fallback to single-point if sequence too short
                        cx = 1
                        c1 = np.concatenate([p1[:cx], p2[cx:]])
                        c2 = np.concatenate([p2[:cx], p1[cx:]])
                elif self.mode == "uniform":
                    # Uniform crossover (per-base random selection)
                    mask = np.random.rand(n_var) < 0.5
                    c1 = np.where(mask, p1, p2)
                    c2 = np.where(mask, p2, p1)
                elif self.mode == "adaptive":
                    # Adaptive: alternate between two-point and uniform by generation
                    use_two_point = (self.generation % 2 == 0)
                    if use_two_point and n_var > 2:
                        # Two-point crossover
                        points = np.sort(np.random.choice(n_var - 1, size=2, replace=False) + 1)
                        c1 = np.concatenate([p1[:points[0]], p2[points[0]:points[1]], p1[points[1]:]])
                        c2 = np.concatenate([p2[:points[0]], p1[points[0]:points[1]], p2[points[1]:]])
                    else:
                        # Uniform crossover
                        mask = np.random.rand(n_var) < 0.5
                        c1 = np.where(mask, p1, p2)
                        c2 = np.where(mask, p2, p1)
                else:
                    raise ValueError(f"Unknown crossover mode: {self.mode}")
            else:
                c1, c2 = p1, p2

            Y[0, i, :] = c1
            Y[1, i, :] = c2

        self.generation += 1
        return Y


class UTRMutation(Mutation):
    """Original fixed-rate mutation operator (kept for backward compatibility)."""
    def __init__(self, prob_per_base: float = 0.03) -> None:
        super().__init__()
        self.prob_per_base = prob_per_base

    def _do(self, problem, X, **kwargs):
        Y = X.copy()
        for i in range(Y.shape[0]):
            for j in range(Y.shape[1]):
                if np.random.rand() < self.prob_per_base:
                    current = Y[i, j]
                    candidates = [0, 1, 2, 3]
                    candidates.remove(int(current))
                    Y[i, j] = np.random.choice(candidates)
        return Y


class UTRMutationAdaptive(Mutation):
    """
    Adaptive mutation operator with decreasing mutation rate over generations.

    The mutation rate decreases as generations progress, implementing an
    exploration → exploitation strategy:
    - Early generations: High mutation rate (broad exploration)
    - Late generations: Low mutation rate (fine-tuning)

    Formula: current_rate = base_rate * (1.0 - 0.5 * progress)
    where progress = generation / max_generations

    Example with base_rate = 0.05:
    - Generation 0:   rate = 0.050 (100% of base)
    - Generation 50:  rate = 0.038 (75% of base)
    - Generation 100: rate = 0.025 (50% of base)
    """
    def __init__(self, base_prob_per_base: float = 0.05, max_generations: int = 100) -> None:
        super().__init__()
        self.base_prob = base_prob_per_base
        self.max_generations = max(max_generations, 1)  # Avoid division by zero
        self.generation = 0

    def _do(self, problem, X, **kwargs):
        # Calculate adaptive mutation rate
        progress = min(self.generation / self.max_generations, 1.0)
        current_prob = self.base_prob * (1.0 - 0.5 * progress)

        Y = X.copy()
        for i in range(Y.shape[0]):
            for j in range(Y.shape[1]):
                if np.random.rand() < current_prob:
                    current = Y[i, j]
                    candidates = [0, 1, 2, 3]
                    candidates.remove(int(current))
                    Y[i, j] = np.random.choice(candidates)

        self.generation += 1
        return Y

    def reset(self):
        """Reset generation counter (useful for multiple runs)."""
        self.generation = 0

    def get_current_rate(self) -> float:
        """Get the current adaptive mutation rate."""
        progress = min(self.generation / self.max_generations, 1.0)
        return self.base_prob * (1.0 - 0.5 * progress)


class UTRRepair(Repair):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._rng = random.Random(config.optimization.seed)
        # Resolved once: 0-based position -> bases forbidden there. Empty unless
        # a splicing risk profile is selected.
        self._forbidden_alts = config.splicing_filter.resolve_forbidden_alts()

    def _do(self, problem, X, **kwargs):
        repaired = []
        for row in X:
            # Convert to sequence with fixed_suffix
            seq = int_array_to_seq(row, fixed_suffix=self.config.constraints.fixed_suffix)

            # Repair constraint violations (forbidden motifs, homopolymers,
            # splicing-risk ALTs). All three are cleared inside one convergence
            # loop, because each step's random replacement can reintroduce a
            # violation of the others.
            seq = repair_sequence(
                seq=seq,
                forbidden_motifs=self.config.constraints.forbidden_motifs,
                max_homopolymer_run=self.config.constraints.max_homopolymer_run,
                forbidden_alts=self._forbidden_alts,
                rng=self._rng,
            )

            # Apply fixed motifs and fixed_suffix to ensure they are preserved
            # This overwrites specific positions after repair
            seq = apply_fixed_motifs(
                seq=seq,
                fixed_motifs=self.config.constraints.fixed_motifs,
                fixed_suffix=self.config.constraints.fixed_suffix,
            )

            # Extract variable part (exclude fixed_suffix)
            variable = seq[: self.config.variable_length]
            repaired.append(seq_to_int_array(variable))
        return np.asarray(repaired, dtype=int)
    