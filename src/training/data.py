"""Thin reader for tokenized memmap shards with a deterministic, resumable cursor.

INDEX-JSON CONTRACT (binding for the data agent)
================================================
A tokenized dataset directory ``data/tokenized/<name>/`` contains:

    index.json
    <shard file 0>
    <shard file 1>
    ...

``index.json`` schema::

    {
      "dtype": "uint32",          // numpy dtype of the token ids: int32 or uint32
      "seq_len": 2048,            // tokens per row; every shard is [num_rows, seq_len]
      "shards": [                 // in canonical read order
        {"name": "shard_0000.bin", "num_rows": 123456},
        {"name": "shard_0001.bin", "num_rows": 123456}
      ]
    }

Each shard file is a raw little-endian C-order memmap of shape
``[num_rows, seq_len]`` and the dtype above (no header). Rows are full packed
sequences; the data agent is responsible for shuffling document order before
writing, so readers consume rows strictly sequentially.

Cursor semantics
----------------
The reader exposes a global row index over the concatenation of all shards
(in index.json order). A cursor is the pair ``(shard_idx, row_idx)``;
``global_row = shard_offsets[shard_idx] + row_idx``. Reading is strictly
sequential and therefore exactly reproducible from a saved cursor.

Job sharding
------------
``num_jobs``/``job_index`` (or an explicit ``row_range``) restricts a job to a
contiguous slice of the global row space, so concurrent jobs read disjoint
data. Slices are ``numpy.array_split``-style: first ``total % num_jobs`` slices
get one extra row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALLOWED_DTYPES = {"int32", "uint32", "uint16", "int64"}


@dataclass(frozen=True)
class Cursor:
    """Position of the *next* row to read, in global-row coordinates."""

    global_row: int

    def to_json(self) -> dict:
        return {"global_row": int(self.global_row)}

    @staticmethod
    def from_json(obj: dict) -> "Cursor":
        return Cursor(global_row=int(obj["global_row"]))


def job_row_range(total_rows: int, num_jobs: int, job_index: int) -> tuple[int, int]:
    """Contiguous disjoint [start, stop) slice of global rows for this job."""
    assert 0 <= job_index < num_jobs
    base, rem = divmod(total_rows, num_jobs)
    start = job_index * base + min(job_index, rem)
    stop = start + base + (1 if job_index < rem else 0)
    return start, stop


class TokenShardReader:
    """Sequential reader over memmap token shards.

    Yields int64 numpy arrays of shape [n, seq_len] (n <= requested batch, only
    short on the final batch of the job's range). No shuffling: determinism and
    resumability come from strict sequential order + the cursor.
    """

    def __init__(
        self,
        tokenized_dir: str | Path,
        seq_len: int | None = None,
        num_jobs: int = 1,
        job_index: int = 0,
        row_range: tuple[int, int] | None = None,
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
        # this module's docstring contract says {"name","num_rows"}.
        shards = self.index["shards"]
        self.shard_rows = [int(s.get("num_rows", s.get("rows"))) for s in shards]
        self.shard_paths = [self.dir / s.get("name", s.get("file")) for s in shards]
        # shard_offsets[i] = global row index of the first row of shard i.
        self.shard_offsets = np.concatenate([[0], np.cumsum(self.shard_rows)])
        self.total_rows = int(self.shard_offsets[-1])

        if row_range is not None:
            self.start, self.stop = int(row_range[0]), int(row_range[1])
        else:
            self.start, self.stop = job_row_range(self.total_rows, num_jobs, job_index)
        assert 0 <= self.start <= self.stop <= self.total_rows

        self._mmaps: dict[int, np.memmap] = {}
        self.cursor = Cursor(global_row=self.start)

    # ------------------------------------------------------------------ state
    def set_cursor(self, cursor: Cursor) -> None:
        assert self.start <= cursor.global_row <= self.stop, (
            f"cursor {cursor.global_row} outside job range "
            f"[{self.start}, {self.stop}]"
        )
        self.cursor = cursor

    def rows_remaining(self) -> int:
        return self.stop - self.cursor.global_row

    def tokens_remaining(self) -> int:
        return self.rows_remaining() * self.seq_len

    def shard_pos(self) -> tuple[int, int]:
        """(shard_idx, row_idx) form of the current cursor."""
        g = self.cursor.global_row
        # Last shard idx whose offset <= g. searchsorted 'right' - 1.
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
            # Keep at most 2 shards mapped (current + previous).
            for k in list(self._mmaps):
                if k not in (shard_idx, shard_idx - 1):
                    del self._mmaps[k]
        return self._mmaps[shard_idx]

    def next_batch(self, num_rows: int) -> np.ndarray | None:
        """Read the next `num_rows` rows; returns int64 [n, seq_len], or None at
        end of the job's range. n < num_rows only on the final batch."""
        num_rows = min(num_rows, self.rows_remaining())
        if num_rows <= 0:
            return None
        out = np.empty((num_rows, self.seq_len), dtype=np.int64)
        filled = 0
        while filled < num_rows:
            shard_idx, row_idx = self.shard_pos()
            take = min(num_rows - filled, self.shard_rows[shard_idx] - row_idx)
            mm = self._mmap(shard_idx)
            out[filled : filled + take] = mm[row_idx : row_idx + take].astype(np.int64)
            filled += take
            self.cursor = Cursor(global_row=self.cursor.global_row + take)
        return out
