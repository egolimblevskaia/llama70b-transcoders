"""End-to-end ce_recovery.evaluate() on a tiny random Llama (CPU).

Validates the hook plumbing with exact invariants:
  * substituting the TRUE mlp output (perfect transcoder) => patched CE == clean CE
  * substituting zeros => patched CE == zero-ablated CE
plus a smoke run with a real (random) EvalTranscoder.
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.evals import ce_recovery  # noqa: E402
from src.evals.reader import EvalShardReader  # noqa: E402

VOCAB = 128
D_MODEL = 32
SEQ = 16
LAYERS = [1]


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    model.requires_grad_(False)
    return model


def make_reader(tmp_path, n_rows=6):
    rng = np.random.default_rng(0)
    toks = rng.integers(0, VOCAB, size=(n_rows, SEQ)).astype("uint32")
    toks.tofile(tmp_path / "shard_0000.bin")
    with open(tmp_path / "index.json", "w") as f:
        json.dump({"dtype": "uint32", "seq_len": SEQ,
                   "shards": [{"name": "shard_0000.bin", "num_rows": n_rows}]}, f)
    return EvalShardReader(tmp_path)


class SubstituteDouble:
    """Transcoder test double: returns the true target ('perfect') or zeros."""

    d_features = 16

    def __init__(self, kind):
        self.kind = kind

    def forward(self, x, mode, l0_acc=None, fire_counter=None, recon_acc=None,
                y_target=None):
        y = y_target.clone() if self.kind == "perfect" else torch.zeros_like(x)
        if l0_acc is not None:
            l0_acc.add(0, x.shape[0])
        if fire_counter is not None:
            fire_counter.update(torch.zeros(self.d_features, dtype=torch.long),
                                x.shape[0])
        if recon_acc is not None:
            recon_acc.update(y_target.float(), y.float())
        return y


def run_eval(tiny_model, tmp_path, variants, modes=("jumprelu",), exclude=()):
    cfg = {
        "modes": list(modes),
        "exclude_tokens": list(exclude),
        "n_eval_tokens": 6 * SEQ,
        "data": {"batch_seqs": 3},
        "dead_min_fires_per_million": 1.0,
    }
    reader = make_reader(tmp_path)
    return ce_recovery.evaluate(
        tiny_model, tiny_model.model.layers, reader, LAYERS, variants, cfg)


def test_perfect_and_zero_substitutes(tiny_model, tmp_path):
    variants = [
        {"name": "perfect", "tc": {L: SubstituteDouble("perfect") for L in LAYERS}},
        {"name": "zero", "tc": {L: SubstituteDouble("zero") for L in LAYERS}},
    ]
    res = run_eval(tiny_model, tmp_path, variants)

    assert res["n_tokens"] == 6 * SEQ
    L = str(LAYERS[0])
    perfect = res["layers"][L]["variants"]["perfect"]["jumprelu"]
    zero = res["layers"][L]["variants"]["zero"]["jumprelu"]

    # Perfect substitution reproduces the clean forward exactly.
    assert perfect["ce_patched"] == pytest.approx(res["ce_clean"], abs=1e-5)
    assert perfect["fvu"] == pytest.approx(0.0, abs=1e-10)
    # Zero substitution IS the zero ablation.
    assert zero["ce_patched"] == pytest.approx(res["layers"][L]["ce_ablate"], abs=1e-5)
    # ce_recovered consistency whenever the denominator is healthy.
    denom = res["layers"][L]["ce_ablate"] - res["ce_clean"]
    if denom > 1e-4:
        assert perfect["ce_recovered"] == pytest.approx(1.0, abs=1e-3)
        assert zero["ce_recovered"] == pytest.approx(0.0, abs=1e-3)


def test_real_eval_transcoder_smoke(tiny_model, tmp_path):
    """Random tiny EvalTranscoder end-to-end: finite metrics, both modes."""
    import math

    from src.evals.transcoders import EvalTranscoder

    torch.manual_seed(0)
    d_f = 48
    state = {
        "W_enc": torch.randn(d_f, D_MODEL) * 0.2,
        "b_enc": torch.zeros(d_f),
        "W_dec": torch.randn(d_f, D_MODEL) * 0.05,
        "b_dec": torch.zeros(D_MODEL),
        "W_skip": torch.eye(D_MODEL) * 0.1,
        "activation_function.threshold": torch.full((d_f,), 0.05),
    }
    tc = EvalTranscoder(state, k=4, chunk_tokens=8, dtype=torch.float32)
    variants = [{"name": "rand", "tc": {L: tc for L in LAYERS}}]
    res = run_eval(tiny_model, tmp_path, variants, modes=("jumprelu", "batchtopk"))

    L = str(LAYERS[0])
    for mode in ("jumprelu", "batchtopk"):
        md = res["layers"][L]["variants"]["rand"][mode]
        for key in ("ce_patched", "fvu", "mse", "l0"):
            assert math.isfinite(md[key]), (mode, key, md)
        assert 0.0 <= md["dead_frac"] <= 1.0
    assert res["layers"][L]["variants"]["rand"]["batchtopk"]["l0"] <= 4 + 1e-6


def test_exclude_tokens_masks_ce(tiny_model, tmp_path):
    """Excluding a token id shrinks the CE token count, never the batch count."""
    variants = [{"name": "zero", "tc": {L: SubstituteDouble("zero") for L in LAYERS}}]
    res_all = run_eval(tiny_model, tmp_path, variants)
    res_masked = run_eval(tiny_model, tmp_path, variants, exclude=[0, 1, 2, 3])
    assert res_masked["n_ce_tokens"] < res_all["n_ce_tokens"]
    assert res_masked["n_tokens"] == res_all["n_tokens"]


def test_ce_loss_sum_matches_direct(tiny_model, tmp_path):
    import torch.nn.functional as F

    reader = make_reader(tmp_path)
    ids = torch.from_numpy(reader.next_batch(2))
    with torch.no_grad():
        logits = tiny_model(input_ids=ids).logits
    ls, n = ce_recovery.ce_loss_sum(logits, ids, [])
    direct = F.cross_entropy(
        logits[:, :-1].reshape(-1, VOCAB).float(),
        ids[:, 1:].reshape(-1), reduction="sum")
    assert n == 2 * (SEQ - 1)
    assert ls == pytest.approx(float(direct), rel=1e-6)
