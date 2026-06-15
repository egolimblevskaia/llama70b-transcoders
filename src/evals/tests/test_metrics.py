"""Pure-logic metric tests (CPU)."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.evals.metrics import (  # noqa: E402
    CEAccumulator,
    FireCounter,
    L0Accumulator,
    ReconAccumulator,
    ce_recovered,
)


# ----------------------------------------------------------------- ce_recovered
def test_ce_recovered_basic():
    assert ce_recovered(2.0, 2.0, 4.0) == 1.0      # patch == clean
    assert ce_recovered(2.0, 4.0, 4.0) == 0.0      # patch == ablate
    assert ce_recovered(2.0, 3.0, 4.0) == 0.5
    assert ce_recovered(2.0, 5.0, 4.0) == -0.5     # worse than ablation
    assert ce_recovered(2.0, 1.5, 4.0) == 1.25     # better than clean (noise)


def test_ce_recovered_degenerate():
    assert math.isnan(ce_recovered(2.0, 2.0, 2.0))   # ablation didn't hurt
    assert math.isnan(ce_recovered(3.0, 2.0, 2.5))   # abl < clean
    assert math.isnan(ce_recovered(2.0, float("nan"), 4.0))


# ----------------------------------------------------------------- accumulators
def test_ce_accumulator():
    acc = CEAccumulator()
    acc.add(10.0, 4)
    acc.add(2.0, 2)
    assert acc.ce == pytest.approx(2.0)
    with pytest.raises(ValueError):
        acc.add(float("nan"), 1)


def test_l0_accumulator():
    acc = L0Accumulator()
    acc.add(30, 10)
    acc.add(10, 10)
    assert acc.l0 == pytest.approx(2.0)
    assert math.isnan(L0Accumulator().l0)


def test_recon_accumulator_matches_direct():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    y = torch.randn(100, 7, generator=g)
    recon = y + 0.1 * torch.randn(100, 7, generator=g)

    acc = ReconAccumulator()
    for s in range(0, 100, 33):  # streamed in uneven chunks
        acc.update(y[s: s + 33], recon[s: s + 33])

    sse = float((y - recon).pow(2).sum())
    tv = float((y - y.mean(0)).pow(2).sum())
    assert acc.n == 100
    assert acc.sse == pytest.approx(sse, rel=1e-6)
    assert acc.total_variance == pytest.approx(tv, rel=1e-6)
    assert acc.fvu == pytest.approx(sse / tv, rel=1e-6)
    assert acc.mse == pytest.approx(sse / 100, rel=1e-6)


def test_recon_accumulator_perfect_recon():
    torch = pytest.importorskip("torch")
    y = torch.randn(50, 3)
    acc = ReconAccumulator()
    acc.update(y, y.clone())
    assert acc.fvu == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------ dead frac
def test_fire_counter_dead_accounting():
    torch = pytest.importorskip("torch")
    fc = FireCounter(4)
    # 2M tokens: feature0 fires 0x, feature1 1x, feature2 2x, feature3 1000x.
    fc.update(torch.tensor([0, 1, 2, 1000]), 1_000_000)
    fc.update(torch.tensor([0, 0, 0, 0]), 1_000_000)
    # threshold = 2M * 1/1e6 = 2 fires; dead = count < 2 -> features 0,1
    assert fc.dead_fraction(1.0) == pytest.approx(2 / 4)
    assert fc.never_fired_fraction == pytest.approx(1 / 4)
    # stricter: <5 fires/1M -> threshold 10 -> features 0,1,2 dead
    assert fc.dead_fraction(5.0) == pytest.approx(3 / 4)


def test_fire_counter_small_sample():
    torch = pytest.importorskip("torch")
    fc = FireCounter(2)
    fc.update(torch.tensor([0, 1]), 1000)  # << 1M tokens
    # threshold = 0.001 -> dead == never fired
    assert fc.dead_fraction(1.0) == pytest.approx(0.5)
    assert math.isnan(FireCounter(2).dead_fraction())
