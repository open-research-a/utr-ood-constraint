"""OOD encoder backed by the clean-room utrinsight_clean package.

This is the only encoder in this package.  It produces the mean of the final
encoder hidden states over nucleotide positions only.  Against the original
authors' own implementation it agrees, at fp32, to a per-row cosine distance of
median 0.0 and maximum 2.4e-7.

Why not ``utrinsight_clean.api.Predictor.embed_sequences(layer="encoder_mean")``:
that helper averages over ``attention_mask``, and the clean tokenizer marks CLS
and EOS as valid positions (``utrinsight_clean/tokenization.py``), so its mean
includes both special tokens.  Their weight is 2/(L+2), i.e. length dependent:
measured against the body-only mean it shifts the L2-normalised embedding by a
cosine distance of 3.0e-3 at 25 nt, 5.0e-4 at 66 nt and 2.0e-4 at 100 nt.  The
OOD decision boundary is a kNN cosine distance of ~0.023 (p90), the reference
sets are 25-100 nt and the design space is a fixed 66 nt -- so ``encoder_mean``
would inject a length-correlated offset into a comparison that is supposed to be
length agnostic.  Body-only pooling avoids that by construction and keeps the
definition identical to the published instrument.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch

_PRECISION_DTYPES = {"fp32": None, "bf16": torch.bfloat16}



def load_clean_predictor(model_path: str, device: str):
    """Load either the published checkpoint or one of our retrained ones.

    The published artifact is a bare ``state_dict`` under the original project's
    parameter names, so it needs ``paper_model.toml`` plus the key mapping that
    ``load_pretrained`` supplies.  Checkpoints written by ``utrinsight_clean``
    training carry their own resolved config and already-correct names, and
    forcing ``paper_model.toml`` onto them would silently ignore it.  Which one
    a file is, is decided by its contents rather than by a config flag.
    """
    import torch
    from utrinsight_clean.api import load_pretrained
    from utrinsight_clean.predict import Predictor

    obj = torch.load(model_path, map_location="cpu")
    is_trained_checkpoint = (
        isinstance(obj, dict) and "model_state_dict" in obj and "config" in obj
    )
    del obj
    if is_trained_checkpoint:
        return Predictor.from_checkpoint(model_path, device=device)
    return load_pretrained(checkpoint_path=model_path, device=device)


PPPL_RETIRED_MESSAGE = (
    "Pseudo-perplexity is not part of the OOD score this package computes: it was "
    "never wired as a GA constraint (OodConstraintEvaluator is kNN-only), so it "
    "carried no signal for this search. Use kNN distance to the reference set instead. "
    "The quantity itself is still measurable -- see compute_pseudo_perplexity in "
    "this module and scripts/pppl/ -- but the ood subcommand does not compute it, "
    "so ood_scores.tsv carries no pseudo_perplexity column. Older files that "
    "already contain pseudo_perplexity / is_ood_pppl_* columns remain readable."
)


class CleanOodEncoder:
    """Mean-pooled encoder embeddings via utrinsight_clean.

    Drop-in for ``OodEncoder`` as far as ``extract_embeddings`` is concerned.
    ``compute_pseudo_perplexity`` is available here for measurement only: PPPL
    is no part of the OOD score or of the GA constraint, and nothing in this
    class puts it back.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        precision: str = "fp32",
        pooling: str = "body_mean",
    ) -> None:
        if pooling != "body_mean":
            raise ValueError(
                f"CleanOodEncoder only implements pooling='body_mean', got {pooling!r}"
            )
        if precision not in _PRECISION_DTYPES:
            raise ValueError(
                f"precision must be one of {sorted(_PRECISION_DTYPES)}, got {precision!r}"
            )

        self._model_path = str(model_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.precision = precision
        self.pooling = pooling

        self._predictor = load_clean_predictor(self._model_path, str(self.device))
        self.model = self._predictor.model
        self.tokenizer = self._predictor.tokenizer
        self.model.eval()

        # Fixed token length the checkpoint was trained with: [CLS] + 100 + [EOS].
        self.fixed_token_length = int(self.tokenizer.config.pad_to_fixed_length)
        self.max_nucleotides = self.fixed_token_length - 2

    # ------------------------------------------------------------------
    # Embedding extraction
    # ------------------------------------------------------------------

    def extract_embeddings(
        self,
        seqs: list[str],
        batch_size: int = 256,
        use_autocast: bool | None = None,
    ) -> np.ndarray:
        """Mean-pool the final encoder hidden states over nucleotide positions.

        Args:
            seqs: RNA (or DNA) sequences.  U is mapped to T, matching the
                  checkpoint's training alphabet.
            batch_size: Sequences per forward pass.
            use_autocast: Accepted for signature compatibility with
                          ``OodEncoder.extract_embeddings``.  Precision is
                          governed by ``self.precision``; passing True while
                          precision is fp32 is an error rather than a silent
                          downgrade, because the precision is recorded in the
                          embedding cache identity.

        Returns:
            Float32 array of shape (N, embed_dim).
        """
        if use_autocast and self.precision == "fp32":
            raise ValueError(
                "use_autocast=True conflicts with precision='fp32'. "
                "Set [model] precision = 'bf16' in the OOD config instead, so the "
                "precision is recorded in the embedding cache identity."
            )

        dtype = _PRECISION_DTYPES[self.precision]
        if dtype is not None and self.device.type == "cuda":
            amp_ctx: contextlib.AbstractContextManager = torch.autocast(
                device_type="cuda", dtype=dtype
            )
        else:
            amp_ctx = contextlib.nullcontext()

        all_embeddings: list[np.ndarray] = []
        n_batches = (len(seqs) + batch_size - 1) // batch_size
        for batch_idx, i in enumerate(range(0, len(seqs), batch_size)):
            if n_batches > 1 and (batch_idx % 10 == 0 or batch_idx == n_batches - 1):
                print(f"    batch {batch_idx + 1}/{n_batches} ({i}/{len(seqs)} seqs)")
            batch = [self.prepare_sequence(s) for s in seqs[i : i + batch_size]]
            input_ids, attention_mask, lengths = self.tokenizer.batch_encode(batch)
            if input_ids.shape[1] != self.fixed_token_length:
                raise RuntimeError(
                    f"Tokenised batch has {input_ids.shape[1]} tokens, expected "
                    f"{self.fixed_token_length}. The checkpoint was trained on a fixed "
                    "[CLS] + 100 + [EOS] layout; a longer batch means a sequence escaped "
                    "truncation and every embedding in this batch would be off-distribution."
                )
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            lengths = lengths.to(self.device)

            with torch.inference_mode(), amp_ctx:
                out = self.model(
                    input_ids,
                    attention_mask,
                    lengths,
                    return_hidden_states=True,
                    return_embedding=True,
                )

            hidden = out.encoder_hidden_states  # (B, T, D), post emb_layer_norm_after
            body = _body_mask(attention_mask)
            weights = body.unsqueeze(-1).to(torch.float32)
            summed = (hidden.float() * weights).sum(dim=1)
            count = weights.sum(dim=1).clamp(min=1.0)
            all_embeddings.append((summed / count).float().cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    def prepare_sequence(self, seq: str) -> str:
        """Map to the training alphabet and truncate to the trained window.

        The clean tokenizer pads to ``max(longest in batch, 102)`` and does not
        truncate, so a single over-length sequence stretches the whole batch past
        the trained 102-token layout and shifts every embedding in it -- the same
        batch-dependent padding failure documented in
        ``scripts/for_uic/PADDING_FIX_SPEC.md``.  The legacy encoder avoided this
        by keeping the 3'-most 100 nt (the end nearest the start codon); doing the
        same here is what makes the two backends comparable.
        """
        dna = seq.replace("U", "T").upper()
        return dna[-self.max_nucleotides :] if len(dna) > self.max_nucleotides else dna

    # ------------------------------------------------------------------
    # Pseudo-perplexity
    # ------------------------------------------------------------------

    def compute_pseudo_perplexity(
        self,
        seqs: list[str],
        mask_batch_size: int = 512,
    ) -> np.ndarray:
        """Masked-LM pseudo-perplexity, one masked position at a time.

        For every nucleotide position of every sequence: replace that position
        with ``<mask>``, run the encoder, and take the negative log probability
        the masked-LM head assigns to the token that was really there.  The
        per-sequence value is ``exp(mean NLL over its positions)``.

        This is the definition the reported PPPL numbers were computed with: one
        mask at a time, log-softmax over the full vocabulary, and nucleotide
        positions only (never CLS, EOS or padding).

        PPPL is *not* part of OOD scoring or of the GA.  It was retired from
        both because it carried no signal for this search, the retired config
        keys stay rejected, and nothing here re-enables them.  Use kNN distance
        to the reference set for OOD decisions.

        **What the head is.**  No objective here trains ``lm_head``, on any
        checkpoint: the published one's ``dense``, ``layer_norm`` and ``bias``
        match UTR-LM's to a relative L2 of 0.000000, and so do arm B's.  The
        output projection is the token embedding, tied by
        ``EncoderStack.tie_lm_head_weight``, which both source checkpoints also
        were.  So every lineage's PPPL is UTR-LM's masked-LM head read out
        through a drifted tied embedding, and they differ only in how far it
        drifted (0.0765 published, 0.1687 arm B).  Nothing scales the
        projection: in UTR-LM the projection *is* the embedding, and
        ``embedding_scale`` is 1.0 and applies on the input side only.

        Args:
            seqs: RNA (or DNA) sequences.
            mask_batch_size: Masked copies per forward pass.  Copies from
                different sequences share a batch.

        Returns:
            Float64 array of shape (N,).  A sequence with no nucleotide
            positions yields NaN rather than a substitute value.
        """
        if not seqs:
            return np.zeros(0, dtype=np.float64)

        mask_id = self.tokenizer.mask_id
        prepared = [self.prepare_sequence(s) for s in seqs]
        input_ids, attention_mask, _ = self.tokenizer.batch_encode(prepared)
        if input_ids.shape[1] != self.fixed_token_length:
            raise RuntimeError(
                f"Tokenised batch has {input_ids.shape[1]} tokens, expected "
                f"{self.fixed_token_length}; see extract_embeddings for why this "
                "is fatal rather than tolerated."
            )

        body = _body_mask(attention_mask)
        pairs = body.nonzero(as_tuple=False)  # (M, 2) of (sequence, position)
        if pairs.numel() == 0:
            return np.full(len(seqs), np.nan, dtype=np.float64)

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        pairs = pairs.to(self.device)

        dtype = _PRECISION_DTYPES[self.precision]
        if dtype is not None and self.device.type == "cuda":
            amp_ctx: contextlib.AbstractContextManager = torch.autocast(
                device_type="cuda", dtype=dtype
            )
        else:
            amp_ctx = contextlib.nullcontext()

        nll_sum = torch.zeros(len(seqs), dtype=torch.float64, device=self.device)
        n_batches = (len(pairs) + mask_batch_size - 1) // mask_batch_size
        for batch_idx, start in enumerate(range(0, len(pairs), mask_batch_size)):
            if n_batches > 1 and (batch_idx % 50 == 0 or batch_idx == n_batches - 1):
                print(f"    mask batch {batch_idx + 1}/{n_batches}")
            chunk = pairs[start : start + mask_batch_size]
            rows, positions = chunk[:, 0], chunk[:, 1]
            ids = input_ids[rows].clone()
            true_tokens = ids[torch.arange(len(chunk), device=self.device), positions]
            ids[torch.arange(len(chunk), device=self.device), positions] = mask_id

            with torch.inference_mode(), amp_ctx:
                hidden = self.model.encoder(ids, attention_mask[rows])
                logits = self.model.encoder.lm_logits(hidden)

            at_mask = logits[torch.arange(len(chunk), device=self.device), positions]
            log_probs = torch.log_softmax(at_mask.float(), dim=-1)
            nll = -log_probs[torch.arange(len(chunk), device=self.device), true_tokens]
            nll_sum.index_add_(0, rows, nll.to(torch.float64))

        counts = body.sum(dim=1).to(self.device).to(torch.float64)
        mean_nll = torch.where(
            counts > 0, nll_sum / counts.clamp(min=1.0), torch.full_like(nll_sum, float("nan"))
        )
        return torch.exp(mean_nll).cpu().numpy().astype(np.float64)


def _body_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Valid positions minus CLS and EOS, per row.

    The clean tokenizer emits ``[CLS, pad..., seq, EOS]`` with the mask True at
    CLS, at every nucleotide and at EOS.  Dropping the first and last True
    position per row leaves the nucleotide body, which is what the published
    embedding definition averages over.
    """
    mask = attention_mask.clone().to(torch.bool)
    for row in range(mask.shape[0]):
        idx = mask[row].nonzero(as_tuple=False).flatten()
        if idx.numel() <= 2:
            # Degenerate: nothing but special tokens.  Leave as-is so the caller
            # sees a zero-count row rather than a silently wrong mean.
            continue
        mask[row, idx[0]] = False
        mask[row, idx[-1]] = False
    return mask
