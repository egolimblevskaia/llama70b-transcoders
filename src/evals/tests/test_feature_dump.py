"""CPU unit tests for the pure top-k-per-latent tracker in feature_dump.

The tracker is the only nontrivial logic that runs without a GPU; these tests
feed it synthetic [N, d_features] activation chunks and assert its recorded top
examples per latent match a brute-force argsort over the full stream.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.evals.feature_dump import TopKTracker, sample_candidate_latents  # noqa: E402


def _brute_force_topk(acts, global_rows, positions, lid_col, k):
    """Reference: top-k positive (value, row, pos) for one latent column."""
    vals = acts[:, lid_col]
    triples = [
        (float(vals[i]), int(global_rows[i]), int(positions[i]))
        for i in range(len(vals))
        if vals[i] > 0
    ]
    # sort by descending value, then by insertion order (stable) as tiebreak
    order = sorted(range(len(triples)), key=lambda i: (-triples[i][0], i))
    return [triples[i] for i in order[:k]]


def test_tracker_matches_brute_force_single_chunk():
    rng = np.random.default_rng(0)
    N, d_features, k = 200, 8, 5
    acts = rng.random((N, d_features))
    acts[acts < 0.3] = 0.0  # introduce non-firing entries
    rows = rng.integers(0, 50, size=N)
    pos = rng.integers(0, 2048, size=N)

    latent_ids = list(range(d_features))
    tracker = TopKTracker(latent_ids, k)
    tracker.update(acts[:, latent_ids], rows, pos)

    for j, lid in enumerate(latent_ids):
        got = tracker.top_examples(lid)
        want = _brute_force_topk(acts, rows, pos, j, k)
        # Compare values (the dominant key); values must match exactly.
        assert [round(v, 6) for v, _, _ in got] == [round(v, 6) for v, _, _ in want], lid
        # Top example's (row, pos) must be the true argmax.
        if want:
            assert got[0][1:] == want[0][1:], lid


def test_tracker_matches_brute_force_chunked():
    """Feeding the same data in several chunks must give the same result as one."""
    rng = np.random.default_rng(7)
    N, d_features, k = 500, 6, 12
    acts = rng.random((N, d_features)) * 5.0
    acts[acts < 1.5] = 0.0
    rows = rng.integers(0, 100, size=N)
    pos = rng.integers(0, 2048, size=N)
    latent_ids = list(range(d_features))

    tracker = TopKTracker(latent_ids, k)
    for s in range(0, N, 37):  # awkward chunk size
        e = s + 37
        tracker.update(acts[s:e, latent_ids], rows[s:e], pos[s:e])

    for j, lid in enumerate(latent_ids):
        got = tracker.top_examples(lid)
        want = _brute_force_topk(acts, rows, pos, j, k)
        assert [round(v, 6) for v, _, _ in got] == [round(v, 6) for v, _, _ in want], lid


def test_tracker_watches_only_subset():
    """Watching a subset of latents must give the same top-k for those latents."""
    rng = np.random.default_rng(3)
    N, d_features, k = 300, 20, 7
    acts = rng.random((N, d_features))
    acts[acts < 0.5] = 0.0
    rows = rng.integers(0, 30, size=N)
    pos = rng.integers(0, 2048, size=N)

    watched = [2, 5, 11, 19]
    tracker = TopKTracker(watched, k)
    tracker.update(acts[:, watched], rows, pos)

    for j, lid in enumerate(watched):
        got = tracker.top_examples(lid)
        want = _brute_force_topk(acts, rows, pos, lid, k)
        assert [round(v, 6) for v, _, _ in got] == [round(v, 6) for v, _, _ in want], lid


def test_fire_counts_and_max_act():
    acts = np.array([
        [0.0, 1.0],
        [2.0, 0.0],
        [3.0, 0.5],
    ])
    rows = [0, 0, 1]
    pos = [0, 1, 0]
    tracker = TopKTracker([0, 1], k=10)
    tracker.update(acts, rows, pos)
    assert tracker.fire_counts[0] == 2
    assert tracker.fire_counts[1] == 2
    assert tracker.max_act[0] == 3.0
    assert tracker.max_act[1] == 1.0


def test_no_firing_examples():
    acts = np.zeros((10, 3))
    tracker = TopKTracker([0, 1, 2], k=5)
    tracker.update(acts, list(range(10)), list(range(10)))
    for lid in (0, 1, 2):
        assert tracker.top_examples(lid) == []
        assert tracker.fire_counts[lid] == 0


def test_sample_candidate_latents_deterministic_and_distinct():
    a = sample_candidate_latents(1000, 50, seed=0)
    b = sample_candidate_latents(1000, 50, seed=0)
    assert a == b
    assert len(a) == len(set(a)) == 50
    assert all(0 <= x < 1000 for x in a)
    # n_candidates capped at d_features
    assert len(sample_candidate_latents(10, 50, seed=0)) == 10
