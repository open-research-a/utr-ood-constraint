# Objective functions for multi-objective optimization
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapters import EmbeddingDistanceAdapter, SimilarityAdapter, UTRInsightAdapter, ViennaRNAAdapter
from .config import AppConfig
from .profiling import profile_section


@dataclass
class ObjectiveResult:
    sequences: list[str]
    translation_scores: np.ndarray
    similarity_scores: np.ndarray
    accessibility_scores: np.ndarray
    looseness_scores: np.ndarray
    constraints: np.ndarray
    ood_constraints: np.ndarray | None = None  # None when OOD constraint is disabled
    raw_similarity_scores: np.ndarray | None = None  # Raw identity (no band scoring); used for as_constraint mode
    emb_distance_scores: np.ndarray | None = None  # None when embedding_distance is disabled
    sim_constraint_violations: np.ndarray | None = None  # None when similarity_constraint is disabled
    mrl_constraint_violations: np.ndarray | None = None  # None when mrl_constraint is disabled


class ObjectiveEvaluator:
    """Evaluate the four objectives of the published search.

      1. predicted translation efficiency (MRL)  -> maximize
      2. similarity to the reference UTR         -> maximize
      3. accessibility                           -> maximize
      4. structural looseness                    -> maximize
         "looseness" here means that the MFE is not extremely low, i.e. that
         the sequence is not over-stabilized.
    """

    def __init__(
        self,
        config: AppConfig,
        utr_adapter: UTRInsightAdapter,
        vienna_adapter: ViennaRNAAdapter,
        similarity_adapter: SimilarityAdapter | None = None,
        ood_evaluator=None,  # OodConstraintEvaluator | None
        emb_distance_adapter: EmbeddingDistanceAdapter | None = None,
        sim_constraint_evaluator=None,  # SimilarityConstraintEvaluator | None
    ) -> None:
        self.config = config
        self.utr_adapter = utr_adapter
        self.vienna_adapter = vienna_adapter
        self.similarity_adapter = similarity_adapter
        self.ood_evaluator = ood_evaluator
        self.emb_distance_adapter = emb_distance_adapter
        self.sim_constraint_evaluator = sim_constraint_evaluator

    @property
    def active_objective_names(self) -> list[str]:
        """Return list of active objective names in F column order."""
        obj = self.config.objectives
        names = []
        if obj.maximize_translation_score:
            names.append("translation")
        # Similarity is excluded from objectives when used as a constraint
        if obj.maximize_similarity and not self.config.similarity.as_constraint:
            names.append("similarity")
        if obj.maximize_accessibility:
            names.append("accessibility")
        if obj.maximize_structure_looseness:
            names.append("looseness")
        if not names:
            raise ValueError("At least one objective must be enabled in [objectives] config")
        return names

    def evaluate(self, seqs: list[str]) -> ObjectiveResult:
        obj_cfg = self.config.objectives
        need_structure = obj_cfg.maximize_accessibility or obj_cfg.maximize_structure_looseness

        with profile_section("Total objective evaluation", count=len(seqs)):
            # Translation scores (and optionally embeddings in a single forward pass)
            need_embeddings = (
                self.emb_distance_adapter is not None
                and self.config.embedding_distance.enabled
            )
            if self.utr_adapter is not None:
                if need_embeddings:
                    _scores, _embeddings = self.utr_adapter.predict_with_embeddings(seqs)
                    translation_scores = np.asarray(_scores, dtype=float)
                else:
                    translation_scores = np.asarray(
                        self.utr_adapter.predict_translation_scores(seqs), dtype=float
                    )
                    _embeddings = None
            else:
                raise ValueError(
                    "utr_adapter is None — cannot compute translation scores without a model"
                )

            # Structure evaluation: only compute during the GA loop when needed as
            # an active objective.  Missing values for inactive objectives are filled
            # in post-optimization via compute_structure_scores_for_archive().
            if need_structure and self.vienna_adapter is not None:
                structure_results = self.vienna_adapter.batch_evaluate_structure(
                    seqs=seqs,
                    local_window_size=self.config.objectives.local_window_size,
                    accessibility_window_size=self.config.objectives.accessibility_window_size,
                )
                accessibility_scores = np.asarray(
                    [x.accessibility for x in structure_results], dtype=float
                )
                # A higher MFE means a less over-stabilized structure
                looseness_scores = np.asarray([x.mfe for x in structure_results], dtype=float)
            else:
                accessibility_scores = np.zeros(len(seqs), dtype=float)
                looseness_scores = np.zeros(len(seqs), dtype=float)

            with profile_section("Similarity scoring", count=len(seqs)):
                if self.similarity_adapter is None:
                    similarity_scores = np.zeros(len(seqs), dtype=float)
                    raw_similarity_scores = None
                else:
                    similarity_scores = np.asarray(
                        self.similarity_adapter.batch_similarity(seqs), dtype=float
                    )
                    # Compute raw identity for constraint mode (bypasses band scoring)
                    if self.config.similarity.as_constraint:
                        raw_similarity_scores = np.asarray(
                            self.similarity_adapter.batch_raw_identity(seqs), dtype=float
                        )
                    else:
                        raw_similarity_scores = None

            with profile_section("Constraint checking", count=len(seqs)):
                constraints = np.asarray(
                    [self._constraint_violation_score(seq) for seq in seqs], dtype=float
                )

            ood_constraints = None
            if self.ood_evaluator is not None:
                with profile_section("OOD constraint", count=len(seqs)):
                    ood_constraints = self.ood_evaluator.compute_violations(seqs)

            # Embedding distance (reuses embeddings already extracted above)
            emb_distance_scores = None
            if need_embeddings and _embeddings is not None:
                with profile_section("Embedding distance", count=len(seqs)):
                    emb_distance_scores = self.emb_distance_adapter.compute_distances(_embeddings)

            # Similarity constraint (identity / embedding / accessibility)
            sim_constraint_violations = None
            if self.sim_constraint_evaluator is not None:
                with profile_section("Similarity constraint", count=len(seqs)):
                    sim_constraint_violations = self.sim_constraint_evaluator.compute_violations(seqs)

            # MRL constraint — uses translation_scores already computed above
            mrl_constraint_violations = None
            if self.config.mrl_constraint.enabled:
                mrc = self.config.mrl_constraint
                viol = np.zeros(len(seqs), dtype=np.float32)
                if mrc.mode in ("upper", "range"):
                    upper = mrc.resolve_upper()
                    viol += np.maximum(0.0, translation_scores - upper)
                if mrc.mode in ("lower", "range"):
                    lower = mrc.resolve_lower()
                    viol += np.maximum(0.0, lower - translation_scores)
                mrl_constraint_violations = viol


        return ObjectiveResult(
            sequences=seqs,
            translation_scores=translation_scores,
            similarity_scores=similarity_scores,
            accessibility_scores=accessibility_scores,
            looseness_scores=looseness_scores,
            constraints=constraints,
            ood_constraints=ood_constraints,
            raw_similarity_scores=raw_similarity_scores,
            emb_distance_scores=emb_distance_scores,
            sim_constraint_violations=sim_constraint_violations,
            mrl_constraint_violations=mrl_constraint_violations,
        )

    @property
    def full_obj_columns(self) -> list[str]:
        """F_full column names (obj_ prefixed), always in canonical order."""
        return ["obj_translation", "obj_similarity", "obj_accessibility", "obj_looseness"]

    def to_full_F(self, result: ObjectiveResult) -> np.ndarray:
        """All four objectives, always, in minimization space.

        Written to the archive and used for visualization, independently of
        which objectives the run actually optimizes.
        Column order: [translation, similarity, accessibility, looseness]
        """
        return np.column_stack([
            -result.translation_scores,
            -result.similarity_scores,
            -result.accessibility_scores,
            -result.looseness_scores,
        ])

    def to_pymoo_F_G(self, result: ObjectiveResult) -> tuple[np.ndarray, np.ndarray]:
        """The F and G matrices pymoo expects.

        pymoo minimizes, so every maximized objective changes sign.  F holds the
        active objectives only.  G <= 0 is feasible.

        When similarity.as_constraint=True, similarity leaves F and enters G as
        (constraint_min - similarity).
        """
        score_map = {
            "translation": result.translation_scores,
            "similarity": result.similarity_scores,
            "accessibility": result.accessibility_scores,
            "looseness": result.looseness_scores,
        }
        f_cols = [-score_map[name] for name in self.active_objective_names]

        g_cols = [result.constraints]
        if self.config.similarity.as_constraint:
            # Use raw identity (not band score) so constraint_min means identity directly
            identity = (
                result.raw_similarity_scores
                if result.raw_similarity_scores is not None
                else result.similarity_scores
            )
            sim_violation = self.config.similarity.constraint_min - identity
            g_cols.append(sim_violation)
        if result.ood_constraints is not None:
            g_cols.append(result.ood_constraints)

        # Embedding distance: add to G (constraint) or F (objective)
        if result.emb_distance_scores is not None:
            emb_cfg = self.config.embedding_distance
            if emb_cfg.as_constraint:
                # G <= 0 is feasible  →  violation = dist - constraint_max
                g_cols.append(result.emb_distance_scores - emb_cfg.constraint_max)
            else:
                # Minimization objective: distance (already positive, lower = better)
                f_cols.append(result.emb_distance_scores)

        # Similarity constraint (always hard constraint; violation already >= 0)
        if result.sim_constraint_violations is not None:
            g_cols.append(result.sim_constraint_violations)

        # MRL constraint (always hard constraint; violation already >= 0)
        if result.mrl_constraint_violations is not None:
            g_cols.append(result.mrl_constraint_violations)

        F = f_cols[0].reshape(-1, 1) if len(f_cols) == 1 else np.column_stack(f_cols)
        G = g_cols[0].reshape(-1, 1) if len(g_cols) == 1 else np.column_stack(g_cols)
        return F, G

    def _constraint_violation_score(self, seq: str) -> float:
        """Total sequence-constraint violation for one sequence.

        Zero or less is feasible; a positive value is a violation.  Multiple
        violations are summed.
        """
        c = self.config.constraints
        violation = 0.0

        gc = (seq.count("G") + seq.count("C")) / max(len(seq), 1)
        if gc < c.gc_min:
            violation += c.gc_min - gc
        if gc > c.gc_max:
            violation += gc - c.gc_max

        for motif in c.forbidden_motifs:
            if motif and motif in seq:
                violation += seq.count(motif)

        if self._has_long_homopolymer(seq, c.max_homopolymer_run):
            violation += 1.0

        return violation

    @staticmethod
    def _has_long_homopolymer(seq: str, max_run: int) -> bool:
        current = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                current += 1
                if current > max_run:
                    return True
            else:
                current = 1
        return False
