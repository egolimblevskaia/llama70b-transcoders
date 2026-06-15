"""Frozen-LLM activation harvesting for a group of adjacent layers.

Two compute-saving tricks (both required by the project spec):

1. TRUNCATED LOADING: before ``from_pretrained``, we set
   ``config.num_hidden_layers = max(hook_layers) + 1``. HF instantiates only
   that many decoder layers and pulls only the matching tensors out of the
   sharded safetensors (extra shards/tensors are simply never materialized).
   We also load ``AutoModel`` (the bare ``LlamaModel``), not the CausalLM
   wrapper, so ``lm_head`` is never allocated. For a hook at layer 10 this
   loads 11/80 of the decoder stack (~21 GB bf16 instead of ~140 GB).

2. EARLY-STOP FORWARD: even within the truncated stack we don't need the final
   norm or anything after the deepest hooked layer's MLP. A forward hook on
   ``layers[deepest].mlp`` raises ``StopForward`` immediately after capturing
   its output; the harvester catches it. (Standard interpretability trick.)
   With truncation to deepest+1 this only skips the final RMSNorm, but it makes
   the harvest robust even if truncation is disabled.

Hook points (binding, see reference/FORMAT_NOTES.md):
    mlp_in  = output of model.layers[i].post_attention_layernorm
              (the pre-MLP RMSNorm output == circuit-tracer mlp.hook_in)
    mlp_out = output of model.layers[i].mlp (before residual add == mlp.hook_out)
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class StopForward(Exception):
    """Raised inside a forward hook to abort the model forward early."""


def load_truncated_model(model_cfg, hook_layers: list[int] | None = None):
    """Load the frozen base model truncated to the deepest hooked layer.

    Returns the bare decoder stack (e.g. LlamaModel), bf16, sharded over the
    job's GPUs via device_map="auto", eval mode, requires_grad=False.
    """
    from transformers import AutoConfig, AutoModel

    hook_layers = hook_layers if hook_layers is not None else model_cfg.hook_layers
    deepest = max(hook_layers)

    config = AutoConfig.from_pretrained(model_cfg.name, revision=model_cfg.revision)
    assert deepest < config.num_hidden_layers
    # The truncation: HF only builds (and only loads weights for) this many
    # decoder layers. Tensors for deeper layers are left untouched on disk.
    config.num_hidden_layers = deepest + 1

    dtype = getattr(torch, model_cfg.dtype)
    max_memory = None
    if model_cfg.max_memory_gb:
        max_memory = {
            (int(k) if str(k).isdigit() else k): f"{v}GiB"
            for k, v in model_cfg.max_memory_gb.items()
        }

    model = AutoModel.from_pretrained(
        model_cfg.name,
        revision=model_cfg.revision,
        config=config,
        torch_dtype=dtype,
        device_map="auto",
        max_memory=max_memory,
        attn_implementation=model_cfg.attn_implementation,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    return model


class ActivationHarvester:
    """Captures (mlp_in, mlp_out) for a group of layers in one forward pass.

    Usage:
        harvester = ActivationHarvester(model, [10, 11, 12])
        acts = harvester.harvest(input_ids)   # {layer: (mlp_in, mlp_out)}
        # each tensor: [batch, seq, d_model], bf16, on that layer's GPU,
        # detached (harvest runs under torch.no_grad()).
    """

    def __init__(self, model: nn.Module, hook_layers: list[int]):
        self.model = model
        self.hook_layers = sorted(hook_layers)
        self.deepest = max(hook_layers)
        # The bare model (LlamaModel) has .layers; a CausalLM wrapper has
        # .model.layers. Support both.
        self.layers = model.layers if hasattr(model, "layers") else model.model.layers
        assert len(self.layers) >= self.deepest + 1, (
            f"model has {len(self.layers)} layers, need {self.deepest + 1}"
        )
        self._capture: dict[int, dict[str, Tensor]] = {}
        self._handles = []
        for layer_idx in self.hook_layers:
            layer = self.layers[layer_idx]
            self._handles.append(
                layer.post_attention_layernorm.register_forward_hook(
                    self._make_in_hook(layer_idx)
                )
            )
            self._handles.append(
                layer.mlp.register_forward_hook(self._make_out_hook(layer_idx))
            )

    def _make_in_hook(self, layer_idx: int):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self._capture.setdefault(layer_idx, {})["in"] = output.detach()

        return hook

    def _make_out_hook(self, layer_idx: int):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self._capture.setdefault(layer_idx, {})["out"] = output.detach()
            if layer_idx == self.deepest:
                # Everything we need is captured; abort the rest of the forward
                # (residual add of this layer, deeper layers, final norm).
                raise StopForward

        return hook

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @torch.no_grad()
    def harvest(self, input_ids: Tensor) -> dict[int, tuple[Tensor, Tensor]]:
        """input_ids: [batch, seq] int64 on the model's first device (or cpu;
        accelerate dispatch moves it). Returns {layer: (mlp_in, mlp_out)},
        each [batch, seq, d_model].

        Note: we deliberately use torch.no_grad() rather than inference_mode();
        inference tensors cannot later be used as autograd-graph inputs in the
        transcoder forward/backward.
        """
        self._capture = {}
        try:
            self.model(input_ids=input_ids, use_cache=False)
        except StopForward:
            pass
        out: dict[int, tuple[Tensor, Tensor]] = {}
        for layer_idx in self.hook_layers:
            cap = self._capture.get(layer_idx, {})
            if "in" not in cap or "out" not in cap:
                raise RuntimeError(
                    f"hooks for layer {layer_idx} did not fire "
                    f"(got keys {sorted(cap)})"
                )
            out[layer_idx] = (cap["in"], cap["out"])
        self._capture = {}
        return out
