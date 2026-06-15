"""CPU verification of the delphi adapter assumptions (reference/delphi source).

These tests run delphi's REAL LatentCache / collect_activations on a tiny
random Llama, validating:
  * transcode=True captures the hookpoint module INPUT, and for
    "layers.L.mlp" that input equals the post_attention_layernorm output
    (the mlp.hook_in our transcoders were trained on);
  * our EvalTranscoder.encode_dense plugs into LatentCache as the encode
    callable, and save_splits/save_config produce the layout LatentDataset
    expects (split safetensors with locations/activations/tokens + config.json).

Skipped (not failed) if delphi's deps are missing from the image — see
TESTING.md.
"""

import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for p in (_ROOT, os.path.join(_ROOT, "reference", "delphi")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

# Stub vllm/faiss/sentence_transformers BEFORE importing delphi (delphi pulls
# them at import time but our pipeline never calls them).
from src.evals.delphi_autointerp import install_optional_dep_stubs  # noqa: E402

install_optional_dep_stubs()
delphi = pytest.importorskip("delphi", reason="delphi deps missing in image")

from src.evals.transcoders import EvalTranscoder  # noqa: E402

VOCAB = 64
D_MODEL = 16
SEQ = 32


@pytest.fixture(scope="module")
def tiny_bare_model():
    from transformers import LlamaConfig, LlamaModel

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaModel(cfg)
    model.eval()
    model.requires_grad_(False)
    return model


def test_transcode_hook_captures_mlp_input(tiny_bare_model):
    """delphi transcode capture == post_attention_layernorm output (mlp.hook_in)."""
    from delphi.latents.collect_activations import collect_activations

    model = tiny_bare_model
    ids = torch.randint(0, VOCAB, (2, SEQ))

    ref = {}
    h = model.layers[1].post_attention_layernorm.register_forward_hook(
        lambda m, i, o: ref.__setitem__("x", o.detach().clone()))
    with torch.no_grad(), collect_activations(
            model, ["layers.1.mlp"], transcode=True) as acts:
        model(ids)
    h.remove()

    captured = acts["layers.1.mlp"]
    assert torch.equal(captured, ref["x"])


def test_latent_cache_with_our_encoder(tiny_bare_model, tmp_path):
    """Full delphi cache phase with EvalTranscoder.encode_dense as encode fn."""
    from delphi.config import CacheConfig
    from delphi.latents import LatentCache

    d_f = 40
    torch.manual_seed(1)
    state = {
        "W_enc": torch.randn(d_f, D_MODEL) * 0.5,
        "b_enc": torch.zeros(d_f),
        "W_dec": torch.randn(d_f, D_MODEL) * 0.1,
        "b_dec": torch.zeros(D_MODEL),
        "W_skip": torch.eye(D_MODEL),
        "activation_function.threshold": torch.full((d_f,), 0.1),
    }
    tc = EvalTranscoder(state, dtype=torch.float32)
    hookpoint = "layers.1.mlp"

    cache = LatentCache(tiny_bare_model, {hookpoint: tc.encode_dense},
                        batch_size=2, transcode=True)
    tokens = torch.randint(0, VOCAB, (8, SEQ))
    cache.run(8 * SEQ, tokens)

    assert cache.width == d_f
    locs = cache.cache.latent_locations[hookpoint]
    acts = cache.cache.latent_activations[hookpoint]
    assert locs.shape[1] == 3 and locs.shape[0] == acts.shape[0]
    assert locs[:, 2].max() < d_f
    assert (acts > 0).all()  # JumpReLU latents are positive

    latents_dir = tmp_path / "latents"
    latents_dir.mkdir()
    cache.save_splits(n_splits=2, save_dir=latents_dir)
    cache.save_config(latents_dir, CacheConfig(cache_ctx_len=SEQ, n_tokens=8 * SEQ),
                      model_name="tiny")

    mod_dir = latents_dir / hookpoint
    splits = sorted(mod_dir.glob("*.safetensors"))
    assert len(splits) == 2
    assert (mod_dir / "config.json").is_file()

    from safetensors.numpy import load_file
    data = load_file(str(splits[0]))
    assert {"locations", "activations", "tokens"} <= set(data)


def test_score_phase_components_constructible():
    """All score-phase pieces import and construct without network/GPU."""
    from delphi.clients import OpenRouter
    from delphi.config import ConstructorConfig, SamplerConfig
    from delphi.explainers import DefaultExplainer
    from delphi.pipeline import Pipe, Pipeline, process_wrapper  # noqa: F401
    from delphi.scorers import DetectionScorer, FuzzingScorer

    client = OpenRouter("m", api_key="k",
                        base_url="http://localhost:8000/v1/chat/completions")
    DefaultExplainer(client, threshold=0.3)
    DetectionScorer(client, n_examples_shown=5, verbose=False, log_prob=False)
    FuzzingScorer(client, n_examples_shown=5, verbose=False, log_prob=False)
    SamplerConfig()
    ConstructorConfig()


def test_select_latents_first_alive(tmp_path):
    from src.evals.delphi_autointerp import select_latents

    log_dir = tmp_path / "log"
    log_dir.mkdir()
    counts = {"layers.1.mlp": torch.tensor([0, 5, 0, 2, 9])}
    torch.save(counts, log_dir / "hookpoint_firing_counts.pt")
    sel = select_latents(tmp_path, ["layers.1.mlp"], n=2, strategy="first_alive")
    assert sel["layers.1.mlp"].tolist() == [1, 3]
    sel = select_latents(tmp_path, ["layers.1.mlp"], n=3, strategy="first")
    assert sel["layers.1.mlp"].tolist() == [0, 1, 2]


def test_openrouter_client_accepts_custom_base_url():
    """The delphi client we use for the OpenAI-compatible endpoint is
    constructible with (model, api_key, base_url) — verified signature."""
    from delphi.clients import OpenRouter

    c = OpenRouter("some-model", api_key="sk-test",
                   base_url="http://localhost:8000/v1/chat/completions")
    assert c.url == "http://localhost:8000/v1/chat/completions"
    assert c.headers["Authorization"] == "Bearer sk-test"
