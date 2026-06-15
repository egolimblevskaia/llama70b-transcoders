"""Config parsing/validation + prod config generation."""

from pathlib import Path

import pytest
import yaml

from src.training import gen_prod_configs
from src.training.config import load_config

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


@pytest.mark.parametrize(
    "name",
    [
        "smoke.yaml",
        "sweep_layer10.yaml",
        "sweep_layer30.yaml",
        "sweep_layer50.yaml",
        "sweep_layer70.yaml",
    ],
)
def test_shipped_configs_load_and_validate(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.total_steps > 0
    assert cfg.training.lr_warmup_steps < cfg.cooldown_start_step
    if "sweep" in name:
        assert len(cfg.variants) == 6
        assert sorted({v.k for v in cfg.variants}) == [24, 32, 48]
        assert sorted({v.lr for v in cfg.variants}) == [7e-5, 2e-4]


def test_variant_tag_format():
    cfg = load_config(CONFIGS / "smoke.yaml")
    assert cfg.variants[0].tag == "variant_k32_lr7e-05"
    assert cfg.variant_dir(40, cfg.variants[0]).parts[-2:] == (
        "layer_40",
        "variant_k32_lr7e-05",
    )


def test_unknown_key_rejected(tmp_path):
    raw = yaml.safe_load((CONFIGS / "smoke.yaml").read_text())
    raw["training"]["typo_key"] = 1
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="typo_key"):
        load_config(p)


def test_prod_groups_cover_all_layers_contiguously():
    groups = gen_prod_configs.prod_groups()
    assert len(groups) == 12
    flat = [L for g in groups for L in g]
    assert flat == list(range(80))
    assert all(len(g) in (6, 7) for g in groups)
    assert sum(len(g) == 7 for g in groups) == 8


def test_gen_prod_configs_outputs_valid(tmp_path):
    gen_prod_configs.main(["--out-dir", str(tmp_path)])
    files = sorted(tmp_path.glob("prod_group*.yaml"))
    assert len(files) == 12
    layers_seen = []
    for f in files:
        cfg = load_config(f)
        layers_seen.extend(cfg.model.hook_layers)
        assert cfg.run_name == f.stem
        assert len(cfg.variants) == 1
        assert cfg.training.token_budget >= 1_500_000_000
        caps = cfg.model.max_memory_gb
        assert set(caps) == {0, 1}
        # Frozen model must fit beside the transcoders.
        n_layers_model = max(cfg.model.hook_layers) + 1
        model_gb = (
            gen_prod_configs.MODEL_EMBED_GB
            + gen_prod_configs.MODEL_LAYER_GB * n_layers_model
        )
        assert sum(caps.values()) >= model_gb
    assert sorted(layers_seen) == list(range(80))
