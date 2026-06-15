"""Sparse skip transcoder with BatchTopK activation.

Architecture (per layer), following EleutherAI/sparsify's SparseCoder
(reference/sparsify/sparsify/sparse_coder.py) with these deliberate deviations:

  * BatchTopK activation: the top ``k * n_tokens`` pre-activations are kept
    across the *whole batch* (flattened over tokens AND features), instead of
    per-token TopK. sparsify only implements per-token topk/groupmax.
  * Decoder init: W_dec = W_enc.clone() with unit-norm rows (sparsify's *SAE*
    convention, applied here to the transcoder as specified for this project;
    sparsify's transcoder branch would zero-init W_dec instead).
  * Per-feature BatchTopK threshold EMA tracked for JumpReLU export.

Weight layout matches the circuit-tracer export orientation exactly
(reference/FORMAT_NOTES.md):

    W_enc  [d_features, d_model]   acts = relu(x @ W_enc.T + b_enc)
    b_enc  [d_features]
    W_dec  [d_features, d_model]   recon = acts @ W_dec + b_dec + x @ W_skip.T
    b_dec  [d_model]
    W_skip [d_model,    d_model]

Inputs/targets are expected pre-normalized by the per-layer scalars
(x = mlp_in / s_in, y = mlp_out / s_out); see norms.py.

Precision: parameters and optimizer state are fp32; matmuls run under bf16
autocast (sparsify's convention: fp32 SAE params + bf16 autocast forward,
~2x faster with negligible quality cost).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .sparsify_vendored import decoder_impl


class TranscoderOutput(NamedTuple):
    fvu: Tensor
    """Fraction of variance unexplained (normalized MSE), scalar."""

    auxk_loss: Tensor
    """AuxK dead-feature revival loss (already scaled per sparsify), scalar."""

    did_fire: Tensor
    """Bool [d_features]: features selected by BatchTopK in this chunk."""

    l0: Tensor
    """Mean number of strictly-positive selected activations per token, scalar."""

    batch_threshold: Tensor
    """Min strictly-positive selected pre-activation in this chunk, scalar.
    NaN if nothing positive was selected."""


class SkipTranscoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_features: int,
        k: int,
        *,
        activation: str = "batchtopk",
        threshold_ema_decay: float = 0.997,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        assert activation in ("batchtopk", "topk")
        self.d_model = d_model
        self.d_features = d_features
        self.k = k
        self.activation = activation
        self.threshold_ema_decay = threshold_ema_decay

        # nn.Linear-style kaiming-uniform init for W_enc (sparsify uses
        # nn.Linear(d_in, num_latents)), zero encoder bias.
        enc = nn.Linear(d_model, d_features, device=device, dtype=torch.float32)
        self.W_enc = nn.Parameter(enc.weight.data.clone())  # [d_features, d_model]
        self.b_enc = nn.Parameter(torch.zeros(d_features, device=device))
        del enc

        # Decoder: encoder transpose with unit-norm rows (project convention).
        w_dec = self.W_enc.data.clone()
        eps = torch.finfo(w_dec.dtype).eps
        w_dec /= w_dec.norm(dim=1, keepdim=True) + eps
        self.W_dec = nn.Parameter(w_dec)  # [d_features, d_model]

        # b_dec zero here; data-dependent init (mean of first-batch targets, per
        # sparsify trainer.py) is applied by the trainer via init_from_data().
        self.b_dec = nn.Parameter(torch.zeros(d_model, device=device))

        # Skip connection: zeros, per sparsify (sparse_coder.py W_skip init).
        self.W_skip = nn.Parameter(torch.zeros(d_model, d_model, device=device))

        # --- Non-trainable state (saved/restored by checkpoint.py) ---
        # Per-feature EMA of the min selected (strictly positive) activation of
        # that feature within chunks where it fired. For JumpReLU export.
        self.register_buffer(
            "threshold_ema", torch.zeros(d_features, device=device), persistent=True
        )
        self.register_buffer(
            "threshold_seen",
            torch.zeros(d_features, dtype=torch.bool, device=device),
            persistent=True,
        )
        # Global scalar EMA of the per-chunk batch threshold (min selected
        # positive act across all features) — the BatchTopK-paper variant.
        self.register_buffer(
            "threshold_global", torch.zeros((), device=device), persistent=True
        )
        self.register_buffer(
            "threshold_global_seen",
            torch.zeros((), dtype=torch.bool, device=device),
            persistent=True,
        )
        # Tokens since each feature last fired (dead-feature tracking).
        self.register_buffer(
            "num_tokens_since_fired",
            torch.zeros(d_features, dtype=torch.long, device=device),
            persistent=True,
        )

    # --------------------------------------------------------------- data init
    @torch.no_grad()
    def init_from_data(self, x_mean: Tensor, y_mean: Tensor) -> None:
        """sparsify trainer.py first-step init: center pre-activations and set
        b_dec to the mean target. x_mean/y_mean: [d_model] means of the first
        (normalized) batch."""
        # b_enc = -x_mean @ W_enc.T  ("mean image"), so preacts are centered.
        self.b_enc.data = -(
            x_mean.to(self.W_enc.dtype) @ self.W_enc.data.T
        )
        self.b_dec.data = y_mean.to(self.b_dec.dtype)

    # --------------------------------------------------------------- encoding
    def encode_dense(self, x: Tensor) -> Tensor:
        """ReLU pre-activations. x: [N, d_model] -> [N, d_features]."""
        return torch.relu(
            torch.nn.functional.linear(x, self.W_enc, self.b_enc)
        )

    def batch_topk_mask(self, preacts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Select the top k*N entries of preacts [N, d_features] (flattened).

        Returns (acts, flat_values, flat_indices) where acts is dense
        [N, d_features] with non-selected entries zeroed; gradients flow only
        through selected entries. Ties at the cut-off are broken arbitrarily by
        torch.topk (exactly k*N entries are always selected).
        """
        n_tokens = preacts.shape[0]
        n_sel = min(self.k * n_tokens, preacts.numel())
        flat = preacts.reshape(-1)
        values, indices = torch.topk(flat, n_sel, sorted=False)
        acts = torch.zeros_like(flat).scatter(0, indices, values)
        return acts.view_as(preacts), values, indices

    # ---------------------------------------------------------------- forward
    def decode(self, acts: Tensor, x: Tensor) -> Tensor:
        """acts: [N, d_features] (dense, mostly-zero), x: [N, d_model].
        Returns recon [N, d_model]."""
        return acts @ self.W_dec + self.b_dec + x @ self.W_skip.T

    @torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    )
    def forward(
        self,
        x: Tensor,
        y: Tensor,
        *,
        dead_mask: Tensor | None = None,
        update_thresholds: bool = True,
    ) -> TranscoderOutput:
        """One loss computation on a chunk.

        x: [N, d_model] normalized mlp_in; y: [N, d_model] normalized mlp_out.
        dead_mask: bool [d_features] or None; enables the AuxK loss.
        """
        preacts = self.encode_dense(x)  # [N, d_features]

        if self.activation == "batchtopk":
            acts, sel_values, sel_indices = self.batch_topk_mask(preacts)
            feature_ids = sel_indices % self.d_features
        else:  # per-token topk fallback (sparsify semantics)
            values, idx = torch.topk(preacts, self.k, dim=-1, sorted=False)
            acts = torch.zeros_like(preacts).scatter(-1, idx, values)
            sel_values = values.reshape(-1)
            feature_ids = idx.reshape(-1)

        recon = self.decode(acts, x)
        e = y - recon

        # FVU normalization, per sparsify sparse_coder.py.
        total_variance = (y - y.mean(0)).pow(2).sum()
        fvu = e.pow(2).sum() / total_variance

        # --- AuxK loss: sparsify sparse_coder.py forward(), verbatim logic ---
        if dead_mask is not None and (num_dead := int(dead_mask.sum())) > 0:
            k_aux = y.shape[-1] // 2  # heuristic, OpenAI TopK paper App. B.1
            scale = min(num_dead / k_aux, 1.0)
            k_aux = min(k_aux, num_dead)

            auxk_latents = torch.where(dead_mask[None], preacts, -torch.inf)
            auxk_acts, auxk_indices = auxk_latents.topk(k_aux, sorted=False)

            # Dead latents predict the residual of the live reconstruction.
            # Use a dense scatter + matmul (the same path as decode()), NOT
            # embedding_bag/decoder_impl: embedding_bag's bf16 CUDA backward
            # triggers an illegal memory access the first time this auxk branch
            # runs (when dead features first appear, ~60M tokens — caused the
            # deterministic L70 step-115 crash, 2026-06-13). The dense form is
            # mathematically identical and shares decode()'s proven-safe backward.
            auxk_dense = torch.zeros_like(preacts).scatter(
                -1, auxk_indices, auxk_acts.to(preacts.dtype)
            )
            e_hat = auxk_dense @ self.W_dec + self.b_dec
            auxk_loss = (e_hat - e.detach()).pow(2).sum()
            auxk_loss = scale * auxk_loss / total_variance
        else:
            auxk_loss = recon.new_tensor(0.0)

        # --- Bookkeeping (no grad) ---
        with torch.no_grad():
            pos = sel_values > 0
            did_fire = torch.zeros(
                self.d_features, dtype=torch.bool, device=preacts.device
            )
            did_fire[feature_ids[pos]] = True
            l0 = pos.sum() / preacts.shape[0]

            if pos.any():
                batch_threshold = sel_values[pos].min().float()
            else:
                batch_threshold = torch.tensor(
                    float("nan"), device=preacts.device
                )

            if update_thresholds and self.activation == "batchtopk":
                self._update_thresholds(
                    sel_values[pos].float(), feature_ids[pos], batch_threshold
                )

        return TranscoderOutput(fvu, auxk_loss, did_fire, l0, batch_threshold)

    # -------------------------------------------------------------- thresholds
    @torch.no_grad()
    def _update_thresholds(
        self, pos_values: Tensor, pos_feature_ids: Tensor, batch_threshold: Tensor
    ) -> None:
        """EMA updates of the JumpReLU threshold estimates.

        pos_values: [M] strictly-positive selected activations of this chunk;
        pos_feature_ids: [M] their feature indices.
        """
        if pos_values.numel() == 0 or batch_threshold.isnan():
            return
        d = self.threshold_ema_decay

        # Global scalar EMA of the chunk-min selected activation.
        if self.threshold_global_seen:
            self.threshold_global.mul_(d).add_(batch_threshold * (1 - d))
        else:
            self.threshold_global.copy_(batch_threshold)
            self.threshold_global_seen.fill_(True)

        # Per-feature min selected activation in this chunk.
        per_feat_min = torch.full(
            (self.d_features,), float("inf"), device=pos_values.device
        )
        per_feat_min.scatter_reduce_(
            0, pos_feature_ids, pos_values, reduce="amin", include_self=True
        )
        fired = per_feat_min.isfinite()
        first = fired & ~self.threshold_seen
        rest = fired & self.threshold_seen
        self.threshold_ema[first] = per_feat_min[first]
        self.threshold_ema[rest] = (
            d * self.threshold_ema[rest] + (1 - d) * per_feat_min[rest]
        )
        self.threshold_seen |= fired

    # ------------------------------------------------------------ dead features
    @torch.no_grad()
    def update_fired_counters(self, did_fire_step: Tensor, tokens_in_step: int):
        """Called once per optimizer step with the union of did_fire over all
        chunks in the step (bool [d_features])."""
        self.num_tokens_since_fired += tokens_in_step
        self.num_tokens_since_fired[did_fire_step] = 0

    def dead_mask(self, dead_tokens_threshold: int) -> Tensor:
        return self.num_tokens_since_fired > dead_tokens_threshold

    # ----------------------------------------------------------------- export
    def weights_state_dict(self) -> dict[str, Tensor]:
        """Exactly the tensors documented in CHECKPOINT_FORMAT.md."""
        return {
            "W_enc": self.W_enc.data,
            "b_enc": self.b_enc.data,
            "W_dec": self.W_dec.data,
            "b_dec": self.b_dec.data,
            "W_skip": self.W_skip.data,
            "threshold_ema": self.threshold_ema,
            "threshold_seen": self.threshold_seen,
            "threshold_global": self.threshold_global,
            "threshold_global_seen": self.threshold_global_seen,
            "num_tokens_since_fired": self.num_tokens_since_fired,
        }

    @torch.no_grad()
    def load_weights_state_dict(self, sd: dict[str, Tensor]) -> None:
        for name, tensor in self.weights_state_dict().items():
            tensor.copy_(sd[name].to(tensor.device))
