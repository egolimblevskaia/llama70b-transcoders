"""EvalShardReader cursor / contract tests (CPU, numpy only)."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.evals.reader import EvalShardReader  # noqa: E402

SEQ = 8


def make_dataset(tmp_path, shard_rows=(5, 3), dtype="uint32", seq_len=SEQ):
    rng = np.random.default_rng(0)
    total = sum(shard_rows)
    all_rows = rng.integers(0, 1000, size=(total, seq_len)).astype(dtype)
    shards = []
    off = 0
    for i, n in enumerate(shard_rows):
        name = f"shard_{i:04d}.bin"
        all_rows[off: off + n].tofile(tmp_path / name)
        shards.append({"name": name, "num_rows": n})
        off += n
    with open(tmp_path / "index.json", "w") as f:
        json.dump({"dtype": dtype, "seq_len": seq_len, "shards": shards}, f)
    return all_rows


def test_sequential_read_across_shards(tmp_path):
    rows = make_dataset(tmp_path)
    r = EvalShardReader(tmp_path)
    assert r.total_rows == 8 and r.tokens_remaining() == 8 * SEQ
    b1 = r.next_batch(4)            # rows 0-3 (shard 0)
    b2 = r.next_batch(3)            # rows 4-6 (crosses shard boundary at 5)
    b3 = r.next_batch(10)           # row 7 only (short final batch)
    assert r.next_batch(1) is None  # exhausted
    got = np.concatenate([b1, b2, b3])
    np.testing.assert_array_equal(got, rows.astype(np.int64))
    assert got.dtype == np.int64


def test_start_row_and_max_tokens(tmp_path):
    rows = make_dataset(tmp_path)
    r = EvalShardReader(tmp_path, start_row=2, max_tokens=3 * SEQ)
    assert r.rows_remaining() == 3
    got = r.next_batch(100)
    np.testing.assert_array_equal(got, rows[2:5].astype(np.int64))
    assert r.next_batch(1) is None


def test_max_tokens_rounds_up_to_rows(tmp_path):
    make_dataset(tmp_path)
    r = EvalShardReader(tmp_path, max_tokens=SEQ + 1)  # 1 token over a row
    assert r.rows_remaining() == 2


def test_shard_pos_cursor(tmp_path):
    make_dataset(tmp_path, shard_rows=(5, 3))
    r = EvalShardReader(tmp_path)
    assert r.shard_pos() == (0, 0)
    r.next_batch(5)
    assert r.shard_pos() == (1, 0)
    r.next_batch(2)
    assert r.shard_pos() == (1, 2)


def test_seq_len_mismatch_raises(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(ValueError, match="seq_len"):
        EvalShardReader(tmp_path, seq_len=SEQ + 1)


def test_bad_dtype_raises(tmp_path):
    make_dataset(tmp_path, dtype="uint32")
    idx = json.load(open(tmp_path / "index.json"))
    idx["dtype"] = "float32"
    json.dump(idx, open(tmp_path / "index.json", "w"))
    with pytest.raises(ValueError, match="dtype"):
        EvalShardReader(tmp_path)


def test_shard_size_validation(tmp_path):
    make_dataset(tmp_path)
    # truncate shard 0
    p = tmp_path / "shard_0000.bin"
    data = p.read_bytes()
    p.write_bytes(data[:-4])
    r = EvalShardReader(tmp_path)
    with pytest.raises(ValueError, match="bytes"):
        r.next_batch(1)


def test_bad_start_row(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(ValueError, match="start_row"):
        EvalShardReader(tmp_path, start_row=9)
