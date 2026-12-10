from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from utrinsight_clean import InvalidSequenceError
from utrinsight_clean.config import TokenizerConfig


class Tokenizer:
    def __init__(self, config: TokenizerConfig) -> None:
        self.config = config
        self._token_to_id: Dict[str, int] = {
            tok: i for i, tok in enumerate(config.tokens)
        }
        self._id_to_token: Dict[int, str] = {
            i: tok for i, tok in enumerate(config.tokens)
        }
        self._unknown_token_policy = config.unknown_token_policy

    @property
    def vocab_size(self) -> int:
        return len(self.config.tokens)

    @property
    def pad_id(self) -> int:
        return self._token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self._token_to_id["<unk>"]

    @property
    def mask_id(self) -> int:
        return self._token_to_id["<mask>"]

    @property
    def bos_id(self) -> int:
        if "<bos>" in self._token_to_id:
            return self._token_to_id["<bos>"]
        if "<cls>" in self._token_to_id:
            return self._token_to_id["<cls>"]
        raise KeyError("No <bos> or <cls> token in vocabulary")

    @property
    def eos_id(self) -> int:
        return self._token_to_id["<eos>"]

    def encode(self, canonical_sequence: str) -> List[int]:
        ids: List[int] = []
        if self.config.add_bos:
            ids.append(self.bos_id)
        for ch in canonical_sequence:
            if ch in self._token_to_id:
                ids.append(self._token_to_id[ch])
            elif self._unknown_token_policy == "unk":
                ids.append(self.unk_id)
            else:
                raise InvalidSequenceError(
                    f"Unknown token '{ch}' and unknown_token_policy='error'"
                )
        if self.config.add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: List[int]) -> str:
        chars = []
        for tid in token_ids:
            tok = self._id_to_token.get(tid, "<unk>")
            if tok not in ("<pad>", "<unk>", "<mask>", "<bos>", "<eos>", "<cls>", "N"):
                chars.append(tok)
        return "".join(chars)

    def batch_encode(
        self, sequences: List[str]
    ) -> Tuple[torch.LongTensor, torch.BoolTensor, torch.LongTensor]:
        encoded = [self.encode(seq) for seq in sequences]
        lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        max_len = int(lengths.max().item())

        if self.config.pad_to_fixed_length is not None:
            max_len = max(max_len, self.config.pad_to_fixed_length)

        multiple = self.config.pad_to_multiple_of
        if multiple > 1:
            max_len = ((max_len + multiple - 1) // multiple) * multiple

        batch_size = len(sequences)
        input_ids = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

        left = self.config.padding_side == "left"
        for i, ids in enumerate(encoded):
            t = torch.tensor(ids, dtype=torch.long)
            if left and self.config.add_bos and self.config.add_eos:
                # Reference format: [CLS, pad..., seq_tokens, EOS]
                # CLS stays at position 0, EOS at last position,
                # padding between CLS and sequence tokens.
                input_ids[i, 0] = t[0]
                attention_mask[i, 0] = True
                input_ids[i, max_len - 1] = t[-1]
                attention_mask[i, max_len - 1] = True
                body = t[1:-1]
                if len(body) > 0:
                    body_start = max_len - 1 - len(body)
                    input_ids[i, body_start : max_len - 1] = body
                    attention_mask[i, body_start : max_len - 1] = True
            elif left:
                offset = max_len - len(ids)
                input_ids[i, offset:] = t
                attention_mask[i, offset:] = True
            else:
                input_ids[i, : len(ids)] = t
                attention_mask[i, : len(ids)] = True

        return input_ids, attention_mask, lengths
