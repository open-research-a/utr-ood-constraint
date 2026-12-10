# Archive management for candidate solutions
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(eq=False)
class ArchivedSolution:
    """A solution archived from a specific generation."""
    generation: int
    X: np.ndarray  # Decision variables (sequence encoding)
    F: np.ndarray  # Active objective values (minimization space)
    G: np.ndarray | None = None  # Constraint values
    F_full: np.ndarray | None = None  # All 4 objective values (minimization space)


class SolutionArchive:
    """
    Archive for collecting solutions across generations.
    Used to preserve diversity and select final candidates from multiple generations.
    """

    def __init__(self, start_generation: int = 0, collect_every: int = 1) -> None:
        """
        Initialize archive.

        Args:
            start_generation: Generation to start collecting (default: 0)
            collect_every: Collect every N generations (default: 1)
        """
        self.start_generation = start_generation
        self.collect_every = collect_every
        self.solutions: list[ArchivedSolution] = []

    def update(self, generation: int, population_X: np.ndarray, population_F: np.ndarray, population_G: np.ndarray | None = None, population_F_full: np.ndarray | None = None) -> None:
        """
        Update archive with solutions from current generation.

        Args:
            generation: Current generation number
            population_X: Decision variables for population
            population_F: Objective values for population
            population_G: Constraint values for population (optional)
        """
        if generation < self.start_generation:
            return

        if (generation - self.start_generation) % self.collect_every != 0:
            return

        # Add all solutions from this generation
        for i in range(len(population_X)):
            sol = ArchivedSolution(
                generation=generation,
                X=population_X[i].copy(),
                F=population_F[i].copy(),
                G=population_G[i].copy() if population_G is not None else None,
                F_full=population_F_full[i].copy() if population_F_full is not None else None,
            )
            self.solutions.append(sol)

    def get_all_solutions(self) -> list[ArchivedSolution]:
        """Get all archived solutions."""
        return self.solutions

    def get_feasible_solutions(self) -> list[ArchivedSolution]:
        """
        Get all feasible solutions (G <= 0).

        Returns:
            List of feasible solutions
        """
        feasible = []
        for sol in self.solutions:
            if sol.G is None or np.all(sol.G <= 0):
                feasible.append(sol)
        return feasible

    def get_diverse_candidates(
        self,
        n_candidates: int,
        method: str = "spread",
    ) -> list[ArchivedSolution]:
        """
        Select diverse candidates from archive.

        Args:
            n_candidates: Number of candidates to select
            method: Selection method ("spread", "best", or "pareto")

        Returns:
            List of selected solutions
        """
        feasible = self.get_feasible_solutions()
        if len(feasible) == 0:
            # No feasible solutions, return best by constraint violation
            feasible = sorted(
                self.solutions,
                key=lambda s: np.sum(np.maximum(0, s.G)) if s.G is not None else 0
            )[:min(n_candidates * 2, len(self.solutions))]

        if len(feasible) <= n_candidates:
            return feasible

        if method == "best":
            return self._select_best(feasible, n_candidates)
        elif method == "spread":
            return self._select_spread(feasible, n_candidates)
        elif method == "pareto":
            return self._select_pareto(feasible, n_candidates)
        else:
            raise ValueError(f"Unknown selection method: {method}")

    def _select_best(self, solutions: list[ArchivedSolution], n: int) -> list[ArchivedSolution]:
        """Select top N solutions by first objective."""
        sorted_sols = sorted(solutions, key=lambda s: s.F[0])
        return sorted_sols[:n]

    def _select_spread(self, solutions: list[ArchivedSolution], n: int) -> list[ArchivedSolution]:
        """
        Select solutions with maximum spread in objective space.
        Uses greedy farthest-point sampling.
        """
        if len(solutions) <= n:
            return solutions

        # Start with best solution
        selected = [min(solutions, key=lambda s: s.F[0])]
        remaining = [s for s in solutions if s not in selected]

        # Greedy selection: add farthest point iteratively
        for _ in range(n - 1):
            if not remaining:
                break

            # Find point farthest from selected set
            max_dist = -1
            farthest = None
            for candidate in remaining:
                # Minimum distance to any selected point
                min_dist_to_selected = min(
                    np.linalg.norm(candidate.F - sel.F)
                    for sel in selected
                )
                if min_dist_to_selected > max_dist:
                    max_dist = min_dist_to_selected
                    farthest = candidate

            if farthest is not None:
                selected.append(farthest)
                remaining.remove(farthest)

        return selected

    def _select_pareto(self, solutions: list[ArchivedSolution], n: int) -> list[ArchivedSolution]:
        """
        Select solutions from Pareto front.
        If front has fewer than n solutions, add from next front.
        """
        # Simple Pareto front extraction
        pareto_front = []
        remaining = solutions.copy()

        while remaining and len(pareto_front) < n:
            # Find non-dominated solutions
            front = []
            for candidate in remaining:
                is_dominated = False
                for other in remaining:
                    if candidate is other:
                        continue
                    # Check if other dominates candidate (all objectives <=, at least one <)
                    if np.all(other.F <= candidate.F) and np.any(other.F < candidate.F):
                        is_dominated = True
                        break
                if not is_dominated:
                    front.append(candidate)

            if not front:
                break

            pareto_front.extend(front)
            remaining = [s for s in remaining if s not in front]

        return pareto_front[:n]

    def __len__(self) -> int:
        """Return number of archived solutions."""
        return len(self.solutions)
