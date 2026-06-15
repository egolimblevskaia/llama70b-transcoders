"""Eval/export YAML configs parse and contain the keys the scripts read."""

import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

yaml = pytest.importorskip("yaml")

from src.evals.ce_recovery import parse_layer_spec  # noqa: E402


def load(name):
    with open(os.path.join(_ROOT, "configs", name)) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("name", ["eval_sweep.yaml", "eval_final.yaml"])
def test_eval_config_schema(name):
    cfg = load(name)
    assert os.path.basename(cfg["model"]["path"]) == "Llama-3.3-70B-Instruct"
    assert cfg["data"]["seq_len"] == 2048
    assert isinstance(cfg["n_eval_tokens"], int)  # PyYAML parses 2_000_000 ints
    layers = parse_layer_spec(cfg["layers"])
    assert layers and all(0 <= L < 80 for L in layers)
    assert set(cfg["modes"]) <= {"jumprelu", "batchtopk"}
    for spec in cfg["transcoders"]:
        assert spec["source"] in ("run_dir", "export_dir")
        assert "name" in spec and "path" in spec
        if spec["source"] == "export_dir":
            assert "k" in spec  # batchtopk mode needs k (no variant tag to parse)

    a = cfg["autointerp"]
    assert cfg["data"]["seq_len"] % a["cache_ctx_len"] == 0
    assert a["latents_per_layer"] >= (200 if name == "eval_final.yaml" else 100)
    assert {"base_url", "model", "api_key_env"} <= set(a["explainer"])
    assert set(a["scorers"]) <= {"detection", "fuzz"}


def test_sweep_has_six_variants():
    cfg = load("eval_sweep.yaml")
    assert len(cfg["transcoders"]) == 6
    assert cfg["n_eval_tokens"] in range(2_000_000, 5_000_001)


def test_final_config():
    cfg = load("eval_final.yaml")
    assert cfg["n_eval_tokens"] == 20_000_000
    assert parse_layer_spec(cfg["layers"]) == list(range(80))


def test_export_config():
    cfg = load("export.yaml")
    from src.export.export import parse_layers
    assert parse_layers(str(cfg["layers"])) == list(range(80))
    assert "run_dir" in cfg and "out_dir" in cfg
