"""End-to-end export round-trip, including circuit-tracer's OWN loader.

Covers FORMAT_NOTES.md requirements:
  * exported safetensors keys / shapes / dtype,
  * config.yaml content,
  * raw-space exported forward == s_out * trained-normalized forward(x / s_in),
    where the trained forward is the JumpReLU-mode forward of the checkpoint,
  * circuit-tracer load_transcoder reproduces the same outputs.
"""

import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for p in (_ROOT, os.path.join(_ROOT, "reference", "circuit-tracer")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch = pytest.importorskip("torch")

from src.export import export as export_mod  # noqa: E402
from src.export.checkpoint_adapter import load_trained_transcoder  # noqa: E402
from src.export.export import export_layer, parse_layers  # noqa: E402
from src.export.tests.conftest import LAYER, S_IN, S_OUT  # noqa: E402


def test_parse_layers():
    assert parse_layers("0-3") == [0, 1, 2, 3]
    assert parse_layers("0,5,10") == [0, 5, 10]
    assert parse_layers("0-2,70-71") == [0, 1, 2, 70, 71]
    assert parse_layers("7") == [7]


def _trained_jumprelu_raw_forward(tc, x):
    """y_raw = s_out * normalized JumpReLU forward on x / s_in (fp32 reference)."""
    x_n = x / tc.s_in
    pre = x_n @ tc.W_enc.float().T + tc.b_enc.float()
    f = pre * (pre > tc.threshold.float())
    y_n = f @ tc.W_dec.float() + tc.b_dec.float() + x_n @ tc.W_skip.float().T
    return tc.s_out * y_n


def test_export_layer_and_circuit_tracer_roundtrip(fake_run_dir, tmp_path):
    from safetensors import safe_open

    run_dir, _ = fake_run_dir
    out_dir = str(tmp_path / "export")
    os.makedirs(out_dir)
    entry = export_layer(run_dir, out_dir, LAYER)
    assert entry["s_in"] == S_IN and entry["s_out"] == S_OUT
    assert entry["skip_connection"] is True
    assert entry["n_nonpositive_thresholds"] == 0
    assert entry["n_inf_thresholds"] == 0  # global fallback used, not inf

    path = os.path.join(out_dir, f"layer_{LAYER}.safetensors")
    state = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            state[k] = f.get_tensor(k)

    d_f = state["b_enc"].shape[0]
    d_m = state["b_dec"].shape[0]
    assert set(state) == {"W_enc", "W_dec", "b_enc", "b_dec", "W_skip",
                          "activation_function.threshold"}
    assert state["W_enc"].shape == (d_f, d_m)
    assert state["W_dec"].shape == (d_f, d_m)
    assert state["W_skip"].shape == (d_m, d_m)
    assert state["activation_function.threshold"].shape == (d_f,)
    assert all(v.dtype == torch.bfloat16 for v in state.values())

    # --- circuit-tracer's own loader, fp32 ---
    from circuit_tracer.transcoder.single_layer_transcoder import load_transcoder

    tc_ct = load_transcoder(path, LAYER, lazy_encoder=False, lazy_decoder=False,
                            dtype=torch.float32)
    assert tc_ct.W_skip is not None

    tc = load_trained_transcoder(run_dir, LAYER)
    torch.manual_seed(0)
    x = torch.randn(64, d_m) * S_IN  # raw-scale inputs

    with torch.no_grad():
        y_ct = tc_ct(x)
    y_target = _trained_jumprelu_raw_forward(tc, x)

    # bf16 weights vs fp32 reference: relative tolerance dominated by bf16 mantissa.
    scale = y_target.abs().mean().clamp(min=1e-3).item()
    assert torch.allclose(y_ct, y_target, rtol=2e-2, atol=2e-2 * scale), (
        (y_ct - y_target).abs().max().item()
    )

    # Feature activations are identical in raw and normalized space.
    with torch.no_grad():
        f_ct = tc_ct.encode(x)
    pre_n = (x / tc.s_in) @ tc.W_enc.float().T + tc.b_enc.float()
    f_norm = pre_n * (pre_n > tc.threshold.float())
    nz = f_norm != 0
    assert torch.allclose(f_ct[nz], f_norm[nz], rtol=2e-2, atol=2e-2)


def test_export_main_writes_config_and_manifest(fake_run_dir, tmp_path, monkeypatch):
    import json

    run_dir, _ = fake_run_dir
    out_dir = str(tmp_path / "export_main")
    export_mod.main([
        "--run_dir", run_dir, "--out_dir", out_dir,
        "--layers", str(LAYER), "--allow_partial",
    ])

    with open(os.path.join(out_dir, "config.yaml")) as f:
        cfg_text = f.read()
    import yaml
    cfg = yaml.safe_load(cfg_text)
    # Binding config.yaml contract (FORMAT_NOTES.md): exactly these keys, and NO
    # "activation" key so the loader builds JumpReLU from the stored thresholds.
    assert cfg == {
        "model_name": "meta-llama/Llama-3.3-70B-Instruct",
        "model_kind": "transcoder_set",
        "feature_input_hook": "mlp.hook_in",
        "feature_output_hook": "mlp.hook_out",
    }

    with open(os.path.join(out_dir, "manifest.json")) as f:
        manifest = json.load(f)
    assert manifest["n_layers_exported"] == 1
    assert manifest["layers"][0]["layer"] == LAYER
    assert os.path.isfile(os.path.join(out_dir, "README.md"))


def test_main_refuses_partial_without_flag(fake_run_dir, tmp_path):
    run_dir, _ = fake_run_dir
    with pytest.raises(SystemExit):
        export_mod.main([
            "--run_dir", run_dir, "--out_dir", str(tmp_path / "x"),
            "--layers", str(LAYER),
        ])


def test_verify_export_cli(fake_run_dir, tmp_path):
    """verify_export's own checks pass on a fresh export (incl. fold round-trip)."""
    from src.export import verify_export

    run_dir, _ = fake_run_dir
    out_dir = str(tmp_path / "export_v")
    os.makedirs(out_dir)
    export_layer(run_dir, out_dir, LAYER)
    ok = verify_export.verify_layer(out_dir, LAYER, run_dir=run_dir, n=32,
                                    seed=0, input_scale=S_IN)
    assert ok
