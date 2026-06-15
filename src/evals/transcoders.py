"""Raw-space eval transcoder: loads trained checkpoints or exported safetensors,
runs the skip-transcoder forward in BatchTopK or JumpReLU mode on RAW model
activations, and streams sparsity stats.

Raw-space math (identical to circuit-tracer's SingleLayerTranscoder, see
reference/FORMAT_NOTES.md and src/export/fold.py):

    pre = x @ W_enc.T + b_enc
    f   = JumpReLU:  pre * (pre > threshold)            (threshold > 0 enforced
                                                         by the export adapter)
        = BatchTopK: relu(pre), keep top k*n_chunk_tokens entries of each chunk
                     (training semantics, src/training/transcoder.py: relu
                     BEFORE the top-k, chunk = tc_micro_tokens)
    y   = f @ W_dec + b_dec + x @ W_skip.T

Forward is chunked over tokens (default 8192 = training tc_micro_tokens) which
(1) reproduces training BatchTopK chunk semantics and (2) bounds the dense
[chunk, d_features] buffer (8192 x 131072 bf16 = 2.1 GB transient).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.export.checkpoint_adapter import load_trained_transcoder  # noqa: E402
from src.export.fold import fold_normalization  # noqa: E402

MODES = ("batchtopk", "jumprelu")


class EvalTranscoder:
    """Holds RAW-space weights; callable substitute mlp_in -> mlp_out."""

    def __init__(
        self,
        state: dict[str, torch.Tensor],
        k: Optional[int] = None,
        chunk_tokens: int = 8192,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.W_enc = state["W_enc"].to(device, dtype)            # [d_f, d_m]
        self.b_enc = state["b_enc"].to(device, dtype)            # [d_f]
        self.W_dec = state["W_dec"].to(device, dtype)            # [d_f, d_m]
        self.b_dec = state["b_dec"].to(device, dtype)            # [d_m]
        self.W_skip = (
            state["W_skip"].to(device, dtype) if state.get("W_skip") is not None else None
        )
        thr = state.get("activation_function.threshold", state.get("threshold"))
        self.threshold = thr.to(device, dtype) if thr is not None else None
        self.k = k
        self.chunk_tokens = int(chunk_tokens)
        self.d_features, self.d_model = self.W_enc.shape
        self.device = torch.device(device)
        self.dtype = dtype

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_run_dir(cls, run_dir: str, layer: int, variant: Optional[str] = None,
                     k: Optional[int] = None, **kw) -> "EvalTranscoder":
        """Load a TRAINED checkpoint (normalized space) and fold the norm
        scalers in, so this object acts on raw activations like the export."""
        tc = load_trained_transcoder(run_dir, layer, variant=variant)
        folded = fold_normalization(
            W_enc=tc.W_enc.float(), W_dec=tc.W_dec.float(),
            b_enc=tc.b_enc.float(), b_dec=tc.b_dec.float(),
            W_skip=None if tc.W_skip is None else tc.W_skip.float(),
            threshold=None if tc.threshold is None else tc.threshold.float(),
            s_in=tc.s_in, s_out=tc.s_out,
        )
        if k is None and variant:
            k = _k_from_variant_tag(variant)
        return cls(folded, k=k, **kw)

    @classmethod
    def from_export_dir(cls, export_dir: str, layer: int,
                        k: Optional[int] = None, **kw) -> "EvalTranscoder":
        """Load an exported circuit-tracer layer_<i>.safetensors (raw space)."""
        from safetensors import safe_open

        path = os.path.join(export_dir, f"layer_{layer}.safetensors")
        state: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
        return cls(state, k=k, **kw)

    def to(self, device, dtype: Optional[torch.dtype] = None) -> "EvalTranscoder":
        dtype = dtype or self.dtype
        for name in ("W_enc", "b_enc", "W_dec", "b_dec", "W_skip", "threshold"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.to(device, dtype))
        self.device = torch.device(device)
        self.dtype = dtype
        return self

    # ----------------------------------------------------------------- forward
    def _acts_chunk(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """x [n, d_m] -> dense activations [n, d_f] in the given mode."""
        pre = x @ self.W_enc.T + self.b_enc
        if mode == "jumprelu":
            if self.threshold is None:
                raise ValueError("no threshold available for jumprelu mode")
            return pre * (pre > self.threshold)
        if mode == "batchtopk":
            if self.k is None:
                raise ValueError("k not set; required for batchtopk mode")
            pre = torch.relu(pre)  # training applies relu before BatchTopK
            n_sel = min(self.k * pre.shape[0], pre.numel())
            flat = pre.reshape(-1)
            values, indices = torch.topk(flat, n_sel, sorted=False)
            acts = torch.zeros_like(flat).scatter(0, indices, values)
            return acts.view_as(pre)
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        mode: str,
        l0_acc=None,
        fire_counter=None,
        recon_acc=None,
        y_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [n, d_model] raw mlp_in (any float dtype). Returns y [n, d_model]
        in self.dtype. Optionally updates metric accumulators per chunk:
        l0_acc (L0Accumulator), fire_counter (FireCounter), and recon_acc
        (ReconAccumulator, needs y_target [n, d_model] raw mlp_out).
        """
        assert x.dim() == 2 and x.shape[1] == self.d_model, x.shape
        x = x.to(self.device, self.dtype)
        out = torch.empty_like(x)
        for s in range(0, x.shape[0], self.chunk_tokens):
            xc = x[s: s + self.chunk_tokens]
            f = self._acts_chunk(xc, mode)
            yc = f @ self.W_dec + self.b_dec
            if self.W_skip is not None:
                yc = yc + xc @ self.W_skip.T
            out[s: s + xc.shape[0]] = yc
            if l0_acc is not None:
                l0_acc.add(int((f > 0).sum()), xc.shape[0])
            if fire_counter is not None:
                fire_counter.update((f > 0).sum(0).long().cpu(), xc.shape[0])
            if recon_acc is not None:
                yt = y_target[s: s + xc.shape[0]].to(yc.device)
                recon_acc.update(yt.float(), yc.float())
            del f
        return out

    __call__ = forward

    def encode_dense(self, x: torch.Tensor) -> torch.Tensor:
        """JumpReLU dense latents [.., d_f] for delphi caching. Accepts [..., d_m]."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.d_model).to(self.device, self.dtype)
        outs = []
        for s in range(0, x2.shape[0], self.chunk_tokens):
            xc = x2[s: s + self.chunk_tokens]
            pre = xc @ self.W_enc.T + self.b_enc
            outs.append(pre * (pre > self.threshold))
        return torch.cat(outs, 0).reshape(*lead, self.d_features)


def _k_from_variant_tag(tag: str) -> Optional[int]:
    """'variant_k32_lr7e-05' -> 32 (None if unparsable)."""
    for part in tag.split("_"):
        if part.startswith("k") and part[1:].isdigit():
            return int(part[1:])
    return None
