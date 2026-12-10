from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
import torch
import torch.nn as nn

logger = logging.getLogger("utrinsight_clean")


def load_weights(
    model: nn.Module,
    checkpoint_path: Union[str, Path],
    weight_mapping: Optional[Dict[str, str]] = None,
    strict: bool = False,
    map_location: str = "cpu",
) -> None:
    ckpt = torch.load(str(checkpoint_path), map_location=map_location)
    sd = _extract_state_dict(ckpt)

    if any(k.startswith("module.") for k in sd):
        sd = {k.removeprefix("module."): v for k, v in sd.items()}

    if weight_mapping:
        sd = {weight_mapping.get(k, k): v for k, v in sd.items()}

    sd = _resolve_tied_parameters(model, sd)

    info = model.load_state_dict(sd, strict=strict)
    if info.missing_keys:
        logger.warning("Missing keys: %s", info.missing_keys)
    if info.unexpected_keys:
        logger.warning("Unexpected keys: %s", info.unexpected_keys)


def _resolve_tied_parameters(
    model: nn.Module, sd: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Reduce each group of shared parameters in ``sd`` to a single value.

    Some parameters are one tensor under two names: ``lm_head.weight`` is the
    token embedding reused as the output projection, as in ESM-2.
    ``load_state_dict`` writes such keys in order, so a checkpoint that
    disagrees between the two names would have the second silently overwrite
    the first, leaving the model with a value the checkpoint never specified
    under either name.

    Checkpoints trained against an *untied* head carry an ``lm_head.weight``
    that received no gradient and is therefore not a learned quantity; it is
    dropped here, with a warning naming it, rather than allowed to overwrite
    the embedding.  Any other disagreement is an error.
    """
    by_tensor: Dict[int, list] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        by_tensor.setdefault(id(param), []).append(name)

    drop: list = []
    for names in by_tensor.values():
        present = [n for n in names if n in sd]
        if len(present) < 2:
            continue
        kept = present[0]
        for other in present[1:]:
            same = sd[other].shape == sd[kept].shape and torch.equal(sd[other], sd[kept])
            if same:
                drop.append(other)
                continue
            stale = [n for n in (kept, other) if "lm_head" in n]
            if len(stale) != 1:
                raise ValueError(
                    f"checkpoint disagrees on tied parameters {kept!r} and "
                    f"{other!r}, which are the same tensor in this model"
                )
            logger.warning(
                "Dropping %s: it is tied to %s in this model and the checkpoint "
                "gives the two different values. The masked-LM projection "
                "receives no gradient during supervised training, so the "
                "embedding is the trained value and this entry is stale.",
                stale[0], [n for n in (kept, other) if n != stale[0]][0],
            )
            drop.append(stale[0])
            if stale[0] == kept:
                kept = other

    if not drop:
        return sd
    return {k: v for k, v in sd.items() if k not in drop}


def inspect_checkpoint(path: Union[str, Path]) -> pd.DataFrame:
    ckpt = torch.load(str(path), map_location="cpu")
    sd = _extract_state_dict(ckpt)
    rows = [
        {"key": k, "shape": str(list(v.shape)), "dtype": str(v.dtype), "numel": v.numel()}
        for k, v in sd.items()
    ]
    return pd.DataFrame(rows)


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for candidate in ("model_state_dict", "state_dict"):
            if candidate in checkpoint:
                return checkpoint[candidate]
        if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Could not extract state_dict from checkpoint")
