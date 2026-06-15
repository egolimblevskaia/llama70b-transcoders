"""Per-layer activation-norm estimation (--estimate-norms mode).

Streams ~cfg.norm_estimation_tokens tokens through the frozen model and
computes, per hooked layer, the mean L2 norm over tokens of mlp_in and mlp_out:

    s_in[L]  = mean_t || mlp_in_t  ||_2
    s_out[L] = mean_t || mlp_out_t ||_2

Training then uses x = mlp_in / s_in and y = mlp_out / s_out. The scalers are
saved to runs/<run>/norm_scalers.json and copied into every checkpoint; the
export module folds them back into the weights (reference/FORMAT_NOTES.md,
"Normalization folding at export").

norm_scalers.json schema (FLAT layer map — this exact shape is consumed by
src/export/checkpoint_adapter.load_norm_scalers, which calls int(k) on every
top-level key, so no metadata keys are allowed here)::

    {
      "40": {"s_in": 1.234, "s_out": 5.678},
      ...
    }

Provenance metadata (model, revision, token count, exclude list) is written
next to it as norm_scalers_meta.json.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch

from .config import TrainRunConfig
from .data import TokenShardReader
from .model_harvest import ActivationHarvester


def estimate_norms(
    cfg: TrainRunConfig,
    model,
    reader: TokenShardReader,
) -> dict:
    """Stream tokens and accumulate mean L2 norms. Returns the scalers dict and
    writes it atomically to cfg.norm_scalers_path."""
    harvester = ActivationHarvester(model, cfg.model.hook_layers)
    device0 = "cuda" if torch.cuda.is_available() else "cpu"

    sum_norm_in = {L: 0.0 for L in cfg.model.hook_layers}
    sum_norm_out = {L: 0.0 for L in cfg.model.hook_layers}
    n_tokens = 0
    target = cfg.norm_estimation_tokens
    exclude = torch.tensor(cfg.training.exclude_tokens, dtype=torch.long)

    while n_tokens < target:
        batch = reader.next_batch(cfg.training.model_micro_seqs)
        if batch is None:
            print(f"WARNING: data exhausted at {n_tokens} tokens (< {target})")
            break
        input_ids = torch.from_numpy(batch).to(device0)
        mask = torch.isin(input_ids, exclude.to(device0), invert=True).reshape(-1)

        acts = harvester.harvest(input_ids)
        m = int(mask.sum())
        for L, (mlp_in, mlp_out) in acts.items():
            # [B, S, d] -> [B*S, d]; mean L2 norm over kept tokens, in fp32.
            mi = mlp_in.reshape(-1, mlp_in.shape[-1]).float()
            mo = mlp_out.reshape(-1, mlp_out.shape[-1]).float()
            lm = mask.to(mi.device)
            sum_norm_in[L] += float(mi[lm].norm(dim=-1).sum())
            sum_norm_out[L] += float(mo[lm].norm(dim=-1).sum())
        n_tokens += m

    harvester.remove_hooks()
    assert n_tokens > 0, "no tokens streamed; is the tokenized dataset present?"

    scalers = {
        str(L): {
            "s_in": sum_norm_in[L] / n_tokens,
            "s_out": sum_norm_out[L] / n_tokens,
        }
        for L in cfg.model.hook_layers
    }
    meta = {
        "model": cfg.model.name,
        "revision": cfg.model.revision,
        "seq_len": cfg.data.seq_len,
        "num_tokens": n_tokens,
        "exclude_tokens": list(cfg.training.exclude_tokens),
    }
    save_norm_scalers(cfg.norm_scalers_path, scalers)
    meta_path = cfg.norm_scalers_path.with_name("norm_scalers_meta.json")
    save_norm_scalers(meta_path, meta)
    print(f"Saved norm scalers for {len(scalers)} layers "
          f"({n_tokens:_} tokens) to {cfg.norm_scalers_path}")
    return scalers


def save_norm_scalers(path: str | Path, scalers: dict) -> None:
    """Atomic write (tmp + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(scalers, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_norm_scalers(path: str | Path, hook_layers: list[int]) -> dict[int, tuple[float, float]]:
    """Returns {layer: (s_in, s_out)}. Raises with a helpful message if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"norm scalers not found at {path}. Run "
            f"`python -m src.training.train --config <cfg> --estimate-norms` first."
        )
    with open(path) as f:
        scalers = json.load(f)
    out = {}
    for L in hook_layers:
        entry = scalers.get(str(L))
        if entry is None:
            raise KeyError(f"norm_scalers.json has no entry for layer {L}")
        s_in, s_out = float(entry["s_in"]), float(entry["s_out"])
        assert s_in > 0 and s_out > 0
        out[L] = (s_in, s_out)
    return out
