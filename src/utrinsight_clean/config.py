from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, field_validator

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import tomli_w


class ProjectConfig(BaseModel):
    name: str = "utrinsight-clean"
    seed: int = 42
    output_dir: str = "runs/default"


class DataConfig(BaseModel):
    train_csv: str = ""
    valid_csv: str = ""
    test_csv: str = ""
    sequence_column: str = "sequence"
    target_column: str = "mrl"
    id_column: str = "sequence_id"
    total_reads_column: str = "total_reads"
    # Column holding the per-row experiment indicator as a comma-separated
    # one-hot, e.g. "1,0". Required when model.use_experiment_indicator is set,
    # because the head adds experiment_dense(indicator) to the first MLP layer
    # and that branch stays untrained if nothing is fed to it.
    experiment_indicator_column: str = ""
    include_input_columns: bool = True


class PreprocessingConfig(BaseModel):
    input_alphabet: str = "dna_or_rna"
    canonical_alphabet: str = "rna"
    replace_t_with_u: bool = True
    allow_mixed_t_u: bool = False
    uppercase: bool = True
    strip_whitespace: bool = True
    invalid_sequence_action: Literal["error", "warn", "skip"] = "error"
    min_length: int = 1
    max_length: int = 1022
    trained_domain_min_length: int = 25
    trained_domain_max_length: int = 100
    length_out_of_domain_action: Literal["warn", "error", "ignore"] = "warn"


class TokenizerConfig(BaseModel):
    name: str = "clean_acgu_v1"
    tokens: List[str] = [
        "<pad>", "<unk>", "<mask>", "<bos>", "<eos>",
        "A", "C", "G", "U",
    ]
    add_bos: bool = True
    add_eos: bool = True
    pad_to_batch_max: bool = True
    pad_to_multiple_of: int = 1
    pad_to_fixed_length: Optional[int] = None
    padding_side: Literal["right", "left"] = "right"
    unknown_token_policy: Literal["error", "unk"] = "error"


class EncoderConfig(BaseModel):
    implementation: str = "pytorch_esmlike"
    hidden_size: int = 128
    num_layers: int = 6
    num_attention_heads: int = 16
    intermediate_size: int = 512
    activation: str = "gelu"
    layer_norm_eps: float = 1e-5
    dropout: float = 0.0
    attention_dropout: float = 0.0
    pre_layer_norm: bool = True
    embedding_scale: Union[float, str] = "auto"
    use_learned_position_embedding: bool = True
    use_rotary: bool = False
    token_dropout: bool = True
    position_id_offset: Union[int, str] = "auto"
    max_positions: int = 1026

    @field_validator("embedding_scale", mode="before")
    @classmethod
    def _validate_embedding_scale(cls, v: Any) -> Union[float, str]:
        if isinstance(v, str) and v != "auto":
            return float(v)
        return v

    @field_validator("position_id_offset", mode="before")
    @classmethod
    def _validate_position_id_offset(cls, v: Any) -> Union[int, str]:
        if isinstance(v, str) and v != "auto":
            return int(v)
        return v

    def resolve_embedding_scale(self) -> float:
        if self.embedding_scale == "auto":
            return 1.0
        return float(self.embedding_scale)

    def resolve_position_id_offset(self) -> int:
        if self.position_id_offset == "auto":
            return 1
        return int(self.position_id_offset)


class ModelConfig(BaseModel):
    task: str = "mrl"
    vocab_size: int = 9
    hidden_size: int = 128
    dropout: float = 0.1
    convformer_layers: int = 3
    conv_kernel_sizes: List[int] = [7, 5, 3]
    decoder_behavior: Literal["stacked", "final_block_only"] = "final_block_only"
    convformer_ln_position: Literal["pre_conv", "post_conv"] = "post_conv"
    frame_pooling: bool = True
    frame_pooling_reverse: bool = True
    frame_pooling_modes: List[str] = ["max", "mean"]
    mlp_hidden_dims: List[int] = [40]
    activation: str = "relu"
    output_dim: int = 1
    use_experiment_indicator: bool = False
    experiment_indicator_dim: int = 2
    use_deconv: bool = True
    use_bias_kv: bool = True
    encoder: EncoderConfig = EncoderConfig()


class TrainingConfig(BaseModel):
    epochs: int = 300
    batch_size: int = 64
    optimizer: str = "sgd"
    learning_rate: float = 1e-4
    momentum: float = 0.9
    weight_decay: float = 1e-4
    loss: str = "huber"
    huber_delta: float = 1.0
    gradient_clip_norm: float = 0.0
    amp: bool = False
    num_workers: int = 0
    save_best_metric: str = "r2"
    save_best_mode: str = "max"
    save_last: bool = True
    log_every_steps: int = 50
    eval_every_epochs: int = 1
    freeze_policy: str = "train_all"
    freeze_encoder_n_epochs: int = 0


class CheckpointConfig(BaseModel):
    init_encoder_checkpoint: str = ""
    # YAML mapping checkpoint_key -> encoder_key, applied when warm-starting the
    # encoder. Needed when the warm-start checkpoint follows another project's
    # parameter names (UTR-LM writes layers.N.fc1.*, this package expects
    # layers.N.ffn.fc1.*). Keys are relative to the encoder, not the full model.
    init_encoder_weight_mapping: str = ""
    # Minimum fraction of encoder tensor elements that a warm-start must
    # populate. Training aborts below this, so a key-name mismatch cannot
    # silently leave most of the encoder randomly initialised.
    init_encoder_min_coverage: float = 0.99
    resume_checkpoint: str = ""
    strict_load: bool = False
    save_model_state_only: bool = False


class AppConfig(BaseModel):
    project: ProjectConfig = ProjectConfig()
    data: DataConfig = DataConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    tokenizer: TokenizerConfig = TokenizerConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()

    @classmethod
    def from_toml(cls, path: Union[str, Path]) -> AppConfig:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        return cls(**raw)

    def to_dict(self) -> dict:
        return self.model_dump()

    def save_resolved(self, path: Union[str, Path]) -> None:
        d = self.model_dump(exclude_none=True)
        with open(path, "wb") as f:
            tomli_w.dump(d, f)
