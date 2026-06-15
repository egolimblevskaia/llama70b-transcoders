"""Pure-logic metric accumulators for the eval suite (CPU-testable, no GPU).

All accumulators are streaming: update per batch/chunk, read out at the end.
Torch is imported lazily inside the classes that need it so ce_recovered (plain
floats) is importable anywhere.
"""

from __future__ import annotations

import math


def ce_recovered(ce_clean: float, ce_patch: float, ce_abl: float) -> float:
    """CE-recovered = (CE_abl - CE_patch) / (CE_abl - CE_clean).

    1.0 = patched model matches the clean model; 0.0 = no better than zero
    ablation; can be < 0 (worse than ablation) or > 1 (patch beats clean, noise).
    Returns NaN if the denominator is not positive (degenerate: ablation did not
    hurt — metric meaningless).
    """
    denom = ce_abl - ce_clean
    if not (denom > 0) or math.isnan(ce_patch):
        return float("nan")
    return (ce_abl - ce_patch) / denom


class CEAccumulator:
    """Streaming mean of summed token losses: add(loss_sum, n_tokens)."""

    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.n = 0

    def add(self, loss_sum: float, n_tokens: int) -> None:
        if n_tokens < 0 or math.isnan(loss_sum):
            raise ValueError(f"bad CE update: loss_sum={loss_sum} n={n_tokens}")
        self.loss_sum += float(loss_sum)
        self.n += int(n_tokens)

    @property
    def ce(self) -> float:
        return self.loss_sum / self.n if self.n else float("nan")


class ReconAccumulator:
    """Streaming FVU / MSE of a reconstruction against targets.

    update(y, recon) with float tensors [n, d]. Accumulates in float64:
        sse            = sum ||y - recon||^2
        y_sum [d]      = sum y           (for the global mean)
        y_sq_sum       = sum ||y||^2
    FVU = sse / total_variance, total_variance = y_sq_sum - n * ||mean||^2
    (the exact sum of squared deviations from the GLOBAL eval-set mean —
    matches sparsify's per-batch FVU up to batch-vs-global mean centering).
    MSE here = mean over tokens of the squared error VECTOR norm (sse / n).
    """

    def __init__(self) -> None:
        self.n = 0
        self.sse = 0.0
        self.y_sq_sum = 0.0
        self.y_sum = None  # torch.float64 [d]

    def update(self, y, recon) -> None:
        import torch

        assert y.shape == recon.shape and y.dim() == 2, (y.shape, recon.shape)
        y64 = y.double()
        self.sse += float((y64 - recon.double()).pow(2).sum())
        self.y_sq_sum += float(y64.pow(2).sum())
        s = y64.sum(0)
        self.y_sum = s if self.y_sum is None else self.y_sum + s.to(self.y_sum.device)
        self.n += y.shape[0]

    @property
    def total_variance(self) -> float:
        if self.n == 0:
            return float("nan")
        mean = self.y_sum / self.n
        return self.y_sq_sum - self.n * float(mean.pow(2).sum())

    @property
    def fvu(self) -> float:
        tv = self.total_variance
        return self.sse / tv if tv and tv > 0 else float("nan")

    @property
    def mse(self) -> float:
        return self.sse / self.n if self.n else float("nan")


class L0Accumulator:
    """Mean number of active features per token: add(n_active_total, n_tokens)."""

    def __init__(self) -> None:
        self.active = 0
        self.n = 0

    def add(self, n_active_total: int, n_tokens: int) -> None:
        self.active += int(n_active_total)
        self.n += int(n_tokens)

    @property
    def l0(self) -> float:
        return self.active / self.n if self.n else float("nan")


class FireCounter:
    """Per-feature fire counts -> dead fraction.

    A feature is dead if it fired fewer than (min_per_million / 1e6) per token
    over the evaluated tokens, i.e. count < n_tokens * min_per_million / 1e6.
    With the default 1.0 that is "< 1 fire per 1M tokens". NOTE: with fewer than
    1M eval tokens the threshold is < 1, so dead == "never fired" — fine for the
    sweep, but report n_tokens alongside.
    """

    def __init__(self, d_features: int) -> None:
        import torch

        self.d_features = d_features
        self.counts = torch.zeros(d_features, dtype=torch.long)
        self.n_tokens = 0

    def update(self, fires_per_feature, n_tokens: int) -> None:
        """fires_per_feature: int tensor [d_features] (counts in this chunk)."""
        self.counts += fires_per_feature.to(self.counts.device, self.counts.dtype)
        self.n_tokens += int(n_tokens)

    def dead_fraction(self, min_per_million: float = 1.0) -> float:
        if self.n_tokens == 0:
            return float("nan")
        thresh = self.n_tokens * min_per_million / 1e6
        return float((self.counts.float() < thresh).float().mean())

    @property
    def never_fired_fraction(self) -> float:
        return float((self.counts == 0).float().mean())
