"""Thin sequential reader for tokenized memmap eval shards.

ASSUMED DATA CONTRACT (mirrors src/training/data.py, which is the binding
contract with the data agent — src/data_pipeline had not produced shards when
this was written; re-check `data/tokenized/eval/index.json` once it exists):

    data/tokenized/eval/
        index.json
        <shard files>

index.json::

    {
      "dtype": "uint32",          # numpy dtype of token ids (uint32 for Llama-3 vocab)
      "seq_len": 2048,            # tokens per row; every shard is [num_rows, seq_len]
      "shards": [                 # in canonical read order
        {"name": "shard_0000.bin", "num_rows": 123456},
        ...
      ]
    }

Each shard is a raw little-endian C-order array [num_rows, seq_len] of that
dtype, no header. Rows are full packed sequences. Reading is strictly
sequential from `start_row`, so a fixed (start_row, n rows) always yields the
same tokens — evals are reproducible and disjoint from training by
construction (the data agent writes a separate eval split directory).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ALLOWED_DTYPES = {"int32", "uint32", "uint16", "int64"}


class EvalShardReader:
    """Sequential reader; yields int64 [n, seq_len] batches.

    Args:
        tokenized_dir: directory with index.json + shards.
        seq_len: optional check against index.json.
        start_row: first global row to read (default 0).
        max_tokens: stop after ~this many tokens (rounded up to whole rows);
            None = read everything.
    """

    def __init__(
        self,
        tokenized_dir: str | Path,
        seq_len: int | None = None,
        start_row: int = 0,
        max_tokens: int | None = None,
    ):
        self.dir = Path(tokenized_dir)
        with open(self.dir / "index.json") as f:
            self.index = json.load(f)

        dtype = self.index["dtype"]
        if dtype not in ALLOWED_DTYPES:
            raise ValueError(f"index.json dtype {dtype!r} not in {ALLOWED_DTYPES}")
        self.dtype = np.dtype(dtype)
        self.seq_len = int(self.index["seq_len"])
        if seq_len is not None and seq_len != self.seq_len:
            raise ValueError(
                f"config seq_len {seq_len} != index.json seq_len {self.seq_len}"
            )

        # Accept both shard-entry spellings: the pipeline writes {"file","rows"},
        # the documented contract says {"name","num_rows"}.
        shards = self.index["shards"]
        self.shard_rows = [int(s.get("num_rows", s.get("rows"))) for s in shards]
        self.shard_paths = [self.dir / s.get("name", s.get("file")) for s in shards]
        self.shard_offsets = np.concatenate([[0], np.cumsum(self.shard_rows)])
        self.total_rows = int(self.shard_offsets[-1])

        if not (0 <= start_row <= self.total_rows):
            raise ValueError(f"start_row {start_row} outside [0, {self.total_rows}]")
        self.start = start_row
        if max_tokens is None:
            self.stop = self.total_rows
        else:
            need_rows = -(-int(max_tokens) // self.seq_len)  # ceil
            self.stop = min(self.total_rows, start_row + need_rows)
        self.global_row = self.start
        self._mmaps: dict[int, np.memmap] = {}

    # ------------------------------------------------------------------ state
    def rows_remaining(self) -> int:
        return self.stop - self.global_row

    def tokens_remaining(self) -> int:
        return self.rows_remaining() * self.seq_len

    def shard_pos(self) -> tuple[int, int]:
        """(shard_idx, row_idx) of the cursor (next row to read)."""
        g = self.global_row
        shard_idx = int(np.searchsorted(self.shard_offsets, g, side="right") - 1)
        shard_idx = min(shard_idx, len(self.shard_rows) - 1)
        return shard_idx, g - int(self.shard_offsets[shard_idx])

    # ------------------------------------------------------------------- read
    def _mmap(self, shard_idx: int) -> np.memmap:
        if shard_idx not in self._mmaps:
            expected = self.shard_rows[shard_idx] * self.seq_len * self.dtype.itemsize
            path = self.shard_paths[shard_idx]
            actual = path.stat().st_size
            if actual != expected:
                raise ValueError(
                    f"{path} is {actual} bytes, expected {expected} "
                    f"({self.shard_rows[shard_idx]}x{self.seq_len} {self.dtype})"
                )
            self._mmaps[shard_idx] = np.memmap(
                path, dtype=self.dtype, mode="r",
                shape=(self.shard_rows[shard_idx], self.seq_len),
            )
            for k in list(self._mmaps):  # keep at most 2 shards mapped
                if k not in (shard_idx, shard_idx - 1):
                    del self._mmaps[k]
        return self._mmaps[shard_idx]

    def next_batch(self, num_rows: int) -> np.ndarray | None:
        """Next `num_rows` rows as int64 [n, seq_len]; n < num_rows only on the
        final batch; None when exhausted."""
        num_rows = min(num_rows, self.rows_remaining())
        if num_rows <= 0:
            return None
        out = np.empty((num_rows, self.seq_len), dtype=np.int64)
        filled = 0
        while filled < num_rows:
            shard_idx, row_idx = self.shard_pos()
            take = min(num_rows - filled, self.shard_rows[shard_idx] - row_idx)
            mm = self._mmap(shard_idx)
            out[filled: filled + take] = mm[row_idx: row_idx + take].astype(np.int64)
            filled += take
            self.global_row += take
        return out
