"""Post-Encoder Decoder Behavior audit tests.

Evaluate whether the repository-local post-encoder decoder behaves as
final-block-only (Hypothesis A) or stacked (Hypothesis B).
Neither hypothesis is assumed correct a priori.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from utrinsight_clean.config import ModelConfig, TokenizerConfig
from utrinsight_clean.model import UTRInsightModel
from utrinsight_clean.tokenization import Tokenizer

RESULTS_DIR = Path("docs/cleanroom")
RESULTS_JSON = RESULTS_DIR / "decoder_behavior_test_results.json"

STRICT_TOLERANCE = 1e-6
RELAXED_TOLERANCE = 1e-5


# ---------------------------------------------------------------------------
# Adapter functions (per instruction)
# ---------------------------------------------------------------------------

def build_model_for_decoder_audit():
    """Return a model instance suitable for decoder behavior audit.
    Initialized deterministically."""
    torch.manual_seed(0)
    cfg = ModelConfig()
    model = UTRInsightModel(cfg, pad_id=0, mask_idx=2)
    return model


def make_dummy_batch_for_decoder_audit():
    """Return a small deterministic input batch accepted by the model."""
    torch.manual_seed(0)
    tok = Tokenizer(TokenizerConfig())
    sequences = ["AUGCAUGCAUGCAUGCAUGC", "GGGAAACCCUUUAAAGGG"]
    input_ids, attention_mask, _ = tok.batch_encode(sequences)
    seq_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    return input_ids, attention_mask, seq_lengths


def run_model_for_decoder_audit(model, batch):
    """Run forward pass and return the final prediction tensor."""
    input_ids, attention_mask, seq_lengths = batch
    output = model(input_ids, attention_mask, seq_lengths)
    return output.prediction


def get_post_encoder_blocks(model):
    """Return the ordered list of post-encoder blocks to audit."""
    return list(model.convformer.blocks)


# ---------------------------------------------------------------------------
# Helper: save / append results
# ---------------------------------------------------------------------------

_collected_results = []


def _record_result(result: dict):
    _collected_results.append(result)


def _save_results():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(_collected_results, f, indent=2)


# ---------------------------------------------------------------------------
# Test 1: Zero non-final blocks, check eval output
# ---------------------------------------------------------------------------

class TestZeroNonFinalBlocksEval:
    """If final-block-only: zeroing non-final blocks should not change output.
    If stacked: zeroing should change output."""

    def test_zero_non_final_blocks(self):
        model = build_model_for_decoder_audit()
        model.eval()
        batch = make_dummy_batch_for_decoder_audit()
        blocks = get_post_encoder_blocks(model)

        with torch.no_grad():
            baseline = run_model_for_decoder_audit(model, batch).clone()

        # Zero all non-final block parameters
        for block in blocks[:-1]:
            for param in block.parameters():
                param.data.zero_()

        with torch.no_grad():
            after_zero = run_model_for_decoder_audit(model, batch).clone()

        diff = (baseline - after_zero).abs()
        max_abs_diff = diff.max().item()
        mean_abs_diff = diff.mean().item()

        result = {
            "test_name": "zero_non_final_blocks_eval",
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "tolerance_1e_6_pass": max_abs_diff < STRICT_TOLERANCE,
            "tolerance_1e_5_pass": max_abs_diff < RELAXED_TOLERANCE,
            "interpretation": (
                "consistent with final-block-only"
                if max_abs_diff < RELAXED_TOLERANCE
                else "consistent with stacked or fused"
            ),
        }
        _record_result(result)

        # No assertion on pass/fail — record the observation


# ---------------------------------------------------------------------------
# Test 2: Zero final block, check eval output
# ---------------------------------------------------------------------------

class TestZeroFinalBlockEval:
    """Verify that the final block is connected to downstream prediction."""

    def test_zero_final_block(self):
        model = build_model_for_decoder_audit()
        model.eval()
        batch = make_dummy_batch_for_decoder_audit()
        blocks = get_post_encoder_blocks(model)

        with torch.no_grad():
            baseline = run_model_for_decoder_audit(model, batch).clone()

        # Zero final block parameters
        for param in blocks[-1].parameters():
            param.data.zero_()

        with torch.no_grad():
            after_zero = run_model_for_decoder_audit(model, batch).clone()

        diff = (baseline - after_zero).abs()
        max_abs_diff = diff.max().item()
        mean_abs_diff = diff.mean().item()

        result = {
            "test_name": "zero_final_block_eval",
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "tolerance_1e_6_pass": max_abs_diff < STRICT_TOLERANCE,
            "tolerance_1e_5_pass": max_abs_diff < RELAXED_TOLERANCE,
            "interpretation": (
                "final block NOT connected to prediction — block list may be wrong"
                if max_abs_diff < RELAXED_TOLERANCE
                else "final block IS connected to prediction"
            ),
        }
        _record_result(result)


# ---------------------------------------------------------------------------
# Test 3: Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Check which blocks receive gradients from the loss."""

    def test_gradient_flow(self):
        model = build_model_for_decoder_audit()
        model.train()
        batch = make_dummy_batch_for_decoder_audit()
        blocks = get_post_encoder_blocks(model)

        prediction = run_model_for_decoder_audit(model, batch)
        loss = prediction.sum()
        loss.backward()

        block_results = []
        for i, block in enumerate(blocks):
            params_with_grad = 0
            params_total = 0
            grad_norm_sum = 0.0

            for p in block.parameters():
                params_total += 1
                if p.grad is not None and p.grad.abs().max().item() > 0:
                    params_with_grad += 1
                    grad_norm_sum += p.grad.norm().item()

            block_results.append({
                "block_index": i,
                "has_any_grad": params_with_grad > 0,
                "grad_norm_sum": grad_norm_sum,
                "num_params_with_grad": params_with_grad,
                "num_params_total": params_total,
            })

        result = {
            "test_name": "gradient_flow",
            "blocks": block_results,
        }
        _record_result(result)


# ---------------------------------------------------------------------------
# Test 4: Automatic classification
# ---------------------------------------------------------------------------

class TestAutomaticClassification:
    """Classify behavior based on Test 1-3 results.
    Must run after Test 1-3."""

    def test_classify(self):
        model = build_model_for_decoder_audit()
        model.eval()
        batch = make_dummy_batch_for_decoder_audit()
        blocks = get_post_encoder_blocks(model)

        # --- Reproduce Test 1 inline ---
        with torch.no_grad():
            baseline = run_model_for_decoder_audit(model, batch).clone()

        model_t1 = build_model_for_decoder_audit()
        model_t1.eval()
        blocks_t1 = get_post_encoder_blocks(model_t1)
        for block in blocks_t1[:-1]:
            for param in block.parameters():
                param.data.zero_()
        with torch.no_grad():
            after_zero_nonfinal = run_model_for_decoder_audit(model_t1, batch).clone()

        nonfinal_diff = (baseline - after_zero_nonfinal).abs().max().item()
        nonfinal_no_change = nonfinal_diff < RELAXED_TOLERANCE

        # --- Reproduce Test 2 inline ---
        model_t2 = build_model_for_decoder_audit()
        model_t2.eval()
        blocks_t2 = get_post_encoder_blocks(model_t2)
        for param in blocks_t2[-1].parameters():
            param.data.zero_()
        with torch.no_grad():
            after_zero_final = run_model_for_decoder_audit(model_t2, batch).clone()

        final_diff = (baseline - after_zero_final).abs().max().item()
        final_changes = final_diff > RELAXED_TOLERANCE

        # --- Reproduce Test 3 inline ---
        model_t3 = build_model_for_decoder_audit()
        model_t3.train()
        pred = run_model_for_decoder_audit(model_t3, batch)
        pred.sum().backward()
        blocks_t3 = get_post_encoder_blocks(model_t3)

        nonfinal_no_grad = True
        all_blocks_have_grad = True
        for i, block in enumerate(blocks_t3):
            has_grad = any(
                p.grad is not None and p.grad.abs().max().item() > 0
                for p in block.parameters()
            )
            if i < len(blocks_t3) - 1 and has_grad:
                nonfinal_no_grad = False
            if not has_grad:
                all_blocks_have_grad = False

        # --- Classification logic ---
        if nonfinal_no_change and final_changes and nonfinal_no_grad:
            behavior = "public_compatible_final_block_only"
        elif not nonfinal_no_change and all_blocks_have_grad:
            behavior = "paper_spec_stacked_or_fused"
        else:
            behavior = "ambiguous_or_custom"

        result = {
            "test_name": "automatic_classification",
            "nonfinal_perturbation_max_diff": nonfinal_diff,
            "nonfinal_no_change_within_tolerance": nonfinal_no_change,
            "final_perturbation_max_diff": final_diff,
            "final_changes_output": final_changes,
            "nonfinal_blocks_no_grad": nonfinal_no_grad,
            "all_blocks_have_grad": all_blocks_have_grad,
            "strict_tolerance": STRICT_TOLERANCE,
            "relaxed_tolerance": RELAXED_TOLERANCE,
            "classification": behavior,
        }
        _record_result(result)


# ---------------------------------------------------------------------------
# Checkpoint Test 1: state_dict mechanical inspection
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = Path("paper_reproducstion/model_paper.pkl")


class TestCheckpointStateDict:
    """Mechanical inspection of checkpoint state_dict for post-encoder blocks."""

    @pytest.fixture(scope="class")
    def state_dict(self):
        if not CHECKPOINT_PATH.exists():
            pytest.skip("Checkpoint not available")
        return torch.load(str(CHECKPOINT_PATH), map_location="cpu")

    def test_checkpoint_block_inspection(self, state_dict):
        block_prefix = "convtransformer_decoder"
        block_data = {}

        for key, tensor in state_dict.items():
            if not key.startswith(block_prefix + "."):
                continue
            parts = key.split(".")
            block_idx = int(parts[1])
            if block_idx not in block_data:
                block_data[block_idx] = []
            block_data[block_idx].append({
                "key": key,
                "shape": list(tensor.shape),
                "norm": tensor.float().norm().item(),
                "has_nan": bool(torch.isnan(tensor).any()),
                "has_inf": bool(torch.isinf(tensor).any()),
            })

        blocks_result = []
        all_shapes_by_block = {}
        for idx in sorted(block_data.keys()):
            params = block_data[idx]
            shapes = [p["shape"] for p in params]
            all_shapes_by_block[idx] = shapes
            blocks_result.append({
                "block_index": idx,
                "num_parameters": len(params),
                "parameter_shapes": {p["key"]: p["shape"] for p in params},
                "parameter_norms": {p["key"]: p["norm"] for p in params},
                "has_any_nan": any(p["has_nan"] for p in params),
                "has_any_inf": any(p["has_inf"] for p in params),
            })

        # Check if shapes are same across blocks (note: conv kernel sizes differ)
        unique_shape_sets = set()
        for idx, shapes in all_shapes_by_block.items():
            unique_shape_sets.add(tuple(tuple(s) for s in shapes))

        result = {
            "test_name": "checkpoint_state_dict_inspection",
            "block_prefix": block_prefix,
            "num_blocks_found": len(block_data),
            "block_indices": sorted(block_data.keys()),
            "blocks": blocks_result,
            "all_blocks_same_shape_set": len(unique_shape_sets) == 1,
            "note": (
                "Presence in state_dict does not prove forward-path usage. "
                "Module parameters are saved regardless of prediction contribution."
            ),
        }
        _record_result(result)


# ---------------------------------------------------------------------------
# Checkpoint Test 2: Same checkpoint, two behaviors, output comparison
# ---------------------------------------------------------------------------

class TestCheckpointBehaviorDependency:
    """Load same checkpoint into final-block-only and stacked variants.
    Compare outputs."""

    @pytest.fixture(scope="class")
    def state_dict(self):
        if not CHECKPOINT_PATH.exists():
            pytest.skip("Checkpoint not available")
        return torch.load(str(CHECKPOINT_PATH), map_location="cpu")

    def _build_and_load(self, state_dict):
        """Build a model with checkpoint-compatible config and load weights."""
        cfg = ModelConfig(
            vocab_size=10,
            use_deconv=True,
            use_bias_kv=True,
            mlp_hidden_dims=[40, 160, 40],
            use_experiment_indicator=True,
            encoder=dict(use_rotary=True, token_dropout=True, dropout=0.0, attention_dropout=0.0),
        )
        model = UTRInsightModel(cfg, pad_id=0, mask_idx=2)
        from utrinsight_clean.weights import load_weights
        load_weights(model, str(CHECKPOINT_PATH), strict=False)
        return model

    def _make_checkpoint_batch(self):
        """Create a batch using checkpoint-compatible tokenizer."""
        tok_cfg = TokenizerConfig(
            tokens=["<pad>", "<eos>", "<unk>", "A", "G", "C", "T", "<cls>", "<mask>", "<sep>"],
            add_bos=True,
            add_eos=True,
        )
        tok = Tokenizer(tok_cfg)
        sequences = ["ATGCATGCATGCATGCATGC", "GGGAAACCCTTTAAAGGG"]
        input_ids, attention_mask, _ = tok.batch_encode(sequences)
        seq_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
        exp_indicator = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        return input_ids, attention_mask, seq_lengths, exp_indicator

    def test_behavior_comparison(self, state_dict):
        batch = self._make_checkpoint_batch()
        input_ids, attention_mask, seq_lengths, exp_indicator = batch

        # --- Stacked variant (current implementation) ---
        model_stacked = self._build_and_load(state_dict)
        model_stacked.eval()
        with torch.no_grad():
            out_stacked = model_stacked(
                input_ids, attention_mask, seq_lengths,
                experiment_indicator=exp_indicator,
            ).prediction.clone()

        # --- Final-block-only variant ---
        model_fbo = self._build_and_load(state_dict)
        model_fbo.eval()

        # Monkey-patch: override ConvFormerDecoder.forward to final-block-only
        original_forward = model_fbo.convformer.forward

        def final_block_only_forward(x, attention_mask):
            blocks = list(model_fbo.convformer.blocks)
            for block in blocks:
                _ = block(x, attention_mask)  # execute but discard non-final
            return blocks[-1](x, attention_mask)  # final block gets initial x

        model_fbo.convformer.forward = final_block_only_forward

        with torch.no_grad():
            out_fbo = model_fbo(
                input_ids, attention_mask, seq_lengths,
                experiment_indicator=exp_indicator,
            ).prediction.clone()

        diff = (out_stacked - out_fbo).abs()
        max_abs_diff = diff.max().item()
        mean_abs_diff = diff.mean().item()

        result = {
            "test_name": "checkpoint_behavior_dependency",
            "max_abs_diff_between_behaviors": max_abs_diff,
            "mean_abs_diff_between_behaviors": mean_abs_diff,
            "stacked_output": out_stacked.tolist(),
            "final_block_only_output": out_fbo.tolist(),
            "note": (
                "Same parameter tensors can produce different predictions "
                "if forward behavior differs."
            ),
        }
        _record_result(result)


# ---------------------------------------------------------------------------
# Finalize: save results to JSON (must be last test alphabetically)
# ---------------------------------------------------------------------------

class TestZZFinalize:
    """Save collected results to JSON. Named to run last."""

    def test_save_results(self):
        assert len(_collected_results) > 0, "No test results collected"
        _save_results()
