"""Deterministic binary token dataset backed by `np.memmap`.

Guarantees every experiment (R1-R7) sees the exact same FineWeb-Edu token order
with zero-copy memory-mapped storage and clean token-range slicing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def write_token_bin(
    path: str | Path,
    token_ids: Sequence[int] | np.ndarray | torch.Tensor,
    dtype: np.dtype | str = np.uint32,
) -> int:
    """Write a 1D sequence of token IDs to a flat binary file (`uint32` or `int32`).

    Returns the number of tokens written.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np_dtype = np.dtype(dtype)
    if np_dtype not in (np.dtype(np.uint32), np.dtype(np.int32)):
        raise ValueError(f"Expected uint32 or int32 dtype, got {np_dtype}")

    if isinstance(token_ids, torch.Tensor):
        arr = token_ids.detach().cpu().numpy().reshape(-1).astype(np_dtype, copy=False)
    else:
        arr = np.asarray(token_ids, dtype=np_dtype).reshape(-1)

    arr.tofile(out_path)
    return int(arr.size)


class TokenizedBinDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic fixed-length chunk dataset over a flat `uint32`/`int32` token file.

    Opens the underlying `np.memmap` lazily on first access so instances remain
    safely pickleable for multi-worker `DataLoader`s.
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        start_token: int = 0,
        max_tokens: int | None = None,
        dtype: np.dtype | str = np.uint32,
        stride: int | None = None,
        bos_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Token binary file not found: {self.path}")

        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.uint32), np.dtype(np.int32)):
            raise ValueError(f"Expected uint32 or int32 dtype, got {self.dtype}")

        self.bos_token_id = None if bos_token_id is None else int(bos_token_id)
        min_seq_len = 2 if self.bos_token_id is not None else 1
        if seq_len < min_seq_len:
            raise ValueError(f"seq_len must be >= {min_seq_len}, got {seq_len}")
        self.seq_len = int(seq_len)
        self.payload_len = self.seq_len - 1 if self.bos_token_id is not None else self.seq_len
        self.stride = self.payload_len if stride is None else int(stride)
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")

        file_bytes = os.path.getsize(self.path)
        itemsize = self.dtype.itemsize
        if file_bytes % itemsize != 0:
            raise ValueError(
                f"File size ({file_bytes} bytes) is not a multiple of {self.dtype} itemsize ({itemsize})"
            )
        self.total_file_tokens = file_bytes // itemsize

        if start_token < 0 or start_token > self.total_file_tokens:
            raise ValueError(
                f"start_token ({start_token}) out of range [0, {self.total_file_tokens}]"
            )
        self.start_token = int(start_token)

        if max_tokens is not None:
            if max_tokens < 0:
                raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
            self.end_token = min(self.total_file_tokens, self.start_token + int(max_tokens))
        else:
            self.end_token = self.total_file_tokens

        self.num_tokens = max(0, self.end_token - self.start_token)
        if self.num_tokens < self.payload_len:
            self._num_samples = 0
        else:
            self._num_samples = (self.num_tokens - self.payload_len) // self.stride + 1

        self._memmap: np.memmap | None = None

    def _get_memmap(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(self.path, dtype=self.dtype, mode="r")
        return self._memmap

    @property
    def effective_tokens(self) -> int:
        """Total tokens covered by complete sequences in this dataset."""
        return self._num_samples * self.seq_len

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0:
            idx += self._num_samples
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(f"Sample index {idx} out of range [0, {self._num_samples})")

        mm = self._get_memmap()
        offset = self.start_token + idx * self.stride
        # Copy into a writable int64 array so torch.from_numpy is clean and safe
        payload = np.array(mm[offset : offset + self.payload_len], dtype=np.int64, copy=True)
        if self.bos_token_id is not None:
            tokens = np.empty(self.seq_len, dtype=np.int64)
            tokens[0] = self.bos_token_id
            tokens[1:] = payload
            input_ids = torch.from_numpy(tokens)
            labels = input_ids.clone()
            # Mask out predicting the arbitrary mid-document first token from BOS
            labels[0] = -100
            labels[1] = -100
            return {
                "input_ids": input_ids,
                "labels": labels,
            }

        input_ids = torch.from_numpy(payload)
        return {
            "input_ids": input_ids,
            "labels": input_ids.clone(),
        }
