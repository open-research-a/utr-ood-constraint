# Pymoo problem definition for UTR optimization
from __future__ import annotations

import numpy as np
from pymoo.core.problem import Problem

from .config import AppConfig
from .objectives import ObjectiveEvaluator
from .pymoo_operators import int_array_to_seq


class UTRMultiObjectiveProblem(Problem):
    def __init__(
        self,
        config: AppConfig,
        evaluator: ObjectiveEvaluator,
    ) -> None:
        self.config = config
        self.evaluator = evaluator
        # Cache for full objective F values (minimization space), keyed by X.tobytes()
        self._full_F_lookup: dict[bytes, np.ndarray] = {}
        self._n_full = len(evaluator.full_obj_columns)

        n_ood = 1 if evaluator.ood_evaluator is not None else 0
        n_sim_c = 1 if config.similarity.as_constraint else 0
        n_emb_c = 1 if (evaluator.emb_distance_adapter is not None and config.embedding_distance.as_constraint) else 0
        n_sim_constraint = 1 if evaluator.sim_constraint_evaluator is not None else 0
        n_mrl_c = 1 if config.mrl_constraint.enabled else 0
        super().__init__(
            n_var=config.variable_length,
            n_obj=len(evaluator.active_objective_names),
            n_ieq_constr=1 + n_sim_c + n_ood + n_emb_c + n_sim_constraint + n_mrl_c,
            xl=0,
            xu=3,
            vtype=int,
        )

    def _decode(self, X: np.ndarray) -> list[str]:
        return [
            int_array_to_seq(row, fixed_suffix=self.config.constraints.fixed_suffix)
            for row in X
        ]

    def _evaluate(self, X, out, *args, **kwargs):
        X_arr = np.asarray(X)
        seqs = self._decode(X_arr)
        result = self.evaluator.evaluate(seqs)
        F, G = self.evaluator.to_pymoo_F_G(result)
        F_full = self.evaluator.to_full_F(result)
        out["F"] = F
        out["G"] = G
        # Cache full F values for archive recording
        for i in range(len(X_arr)):
            self._full_F_lookup[X_arr[i].tobytes()] = F_full[i]


