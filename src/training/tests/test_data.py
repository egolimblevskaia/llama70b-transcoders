"""Tests for the memmap shard reader: sequential order, cursor save/restore,
shard-boundary batches, job sharding, size validation."""

import json

import numpy as np
import pytest

from src.training.data import Cursor, TokenShardReader, job_row_range

SEQ_LEN = 8


def write_dataset(tmp_path, shard_rows=(5, 4, 6), dtype="uint32"):
    shards = []
    g = 0
    for i, n in enumerate(shard_rows):
        name = f"shard_{i:04d}.bin"
        arr = np.empty((n, SEQ_LEN), dtype=dtype)
        for r in range(n):
            arr[r] = g * 1000 + np.arange(SEQ_LEN)  # row content encodes global row
            g += 1
        arr.tofile(tmp_path / name)
        shards.append({"name": name, "num_rows": n})
    index = {"dtype": dtype, "seq_len": SEQ_LEN, "shards": shards}
    (tmp_path / "index.json").write_text(json.dumps(index))
    return sum(shard_rows)


def test_sequential_read_across_shard_boundaries(tmp_path):
    total = write_dataset(tmp_path)
    r = TokenShardReader(tmp_path, seq_len=SEQ_LEN)
    seen = []
    while (b := r.next_batch(4)) is not None:
        assert b.dtype == np.int64
        seen.extend(int(row[0]) // 1000 for row in b)
    assert seen == list(range(total))
    assert r.next_batch(4) is None


def test_cursor_resume_mid_shard(tmp_path):
    write_dataset(tmp_path)
    r1 = TokenShardReader(tmp_path, seq_len=SEQ_LEN)
    r1.next_batch(7)  # cursor now mid shard 1
    saved = r1.cursor.to_json()
    rest1 = r1.next_batch(100)

    r2 = TokenShardReader(tmp_path, seq_len=SEQ_LEN)
    r2.set_cursor(Cursor.from_json(saved))
    assert r2.shard_pos() == (1, 2)
    rest2 = r2.next_batch(100)
    assert np.array_equal(rest1, rest2)


def test_job_sharding_disjoint_cover(tmp_path):
    total = write_dataset(tmp_path)
    rows = []
    for j in range(4):
        start, stop = job_row_range(total, 4, j)
        rows.extend(range(start, stop))
        r = TokenShardReader(tmp_path, seq_len=SEQ_LEN, num_jobs=4, job_index=j)
        b = r.next_batch(100)
        got = [] if b is None else [int(x[0]) // 1000 for x in b]
        assert got == list(range(start, stop))
    assert rows == list(range(total))


def test_row_range_override(tmp_path):
    write_dataset(tmp_path)
    r = TokenShardReader(tmp_path, seq_len=SEQ_LEN, row_range=(3, 6))
    b = r.next_batch(100)
    assert [int(x[0]) // 1000 for x in b] == [3, 4, 5]
    assert r.tokens_remaining() == 0


def test_seq_len_and_size_validation(tmp_path):
    write_dataset(tmp_path)
    with pytest.raises(ValueError):
        TokenShardReader(tmp_path, seq_len=16)
    # Corrupt a shard's size.
    p = tmp_path / "shard_0001.bin"
    p.write_bytes(p.read_bytes()[:-4])
    r = TokenShardReader(tmp_path, seq_len=SEQ_LEN)
    r.next_batch(5)  # shard 0 fine
    with pytest.raises(ValueError, match="bytes"):
        r.next_batch(5)


def test_short_final_batch_and_cursor_bounds(tmp_path):
    total = write_dataset(tmp_path)
    r = TokenShardReader(tmp_path, seq_len=SEQ_LEN)
    b = r.next_batch(total - 1)
    assert b.shape[0] == total - 1
    b = r.next_batch(10)
    assert b.shape[0] == 1  # short final batch
    with pytest.raises(AssertionError):
        r.set_cursor(Cursor(global_row=total + 1))
