"""EvalTranscoder: folding equivalence, modes, stats plumbing (CPU torch)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

torch = pytest.importorskip("torch")

from src.evals.metrics import FireCounter, L0Accumulator, ReconAccumulator  # noqa: E402
from src.evals.transcoders import EvalTranscoder, _k_from_variant_tag  # noqa: E402
from src.export.checkpoint_adapter import load_trained_transcoder  # noqa: E402
from src.export.export import export_layer  # noqa: E402
from src.export.tests.conftest import D_MODEL, LAYER, S_IN, make_run_dir  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    rd, _ = make_run_dir(tmp_path)
    return rd


def test_k_from_variant_tag():
    assert _k_from_variant_tag("variant_k32_lr7e-05") == 32
    assert _k_from_variant_tag("variant_k128_lr0.0002") == 128
    assert _k_from_variant_tag("variant_lr0.0002") is None


def test_from_run_dir_matches_trained_normalized_forward(run_dir):
    """Raw-space EvalTranscoder == s_out * trained JumpReLU forward(x / s_in)."""
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32,
                                     chunk_tokens=7)  # odd chunk: exercise chunking
    tc = load_trained_transcoder(run_dir, LAYER)

    torch.manual_seed(0)
    x = torch.randn(40, D_MODEL) * S_IN
    y = ev.forward(x, "jumprelu")

    x_n = x / tc.s_in
    pre = x_n @ tc.W_enc.float().T + tc.b_enc.float()
    f = pre * (pre > tc.threshold.float())
    y_n = f @ tc.W_dec.float() + tc.b_dec.float() + x_n @ tc.W_skip.float().T
    assert torch.allclose(y, tc.s_out * y_n, atol=1e-4)


def test_from_export_dir_matches_from_run_dir(run_dir, tmp_path):
    out_dir = str(tmp_path / "exp")
    os.makedirs(out_dir)
    export_layer(run_dir, out_dir, LAYER)

    ev_run = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32)
    ev_exp = EvalTranscoder.from_export_dir(out_dir, LAYER, dtype=torch.float32)

    torch.manual_seed(1)
    x = torch.randn(16, D_MODEL) * S_IN
    y1 = ev_run.forward(x, "jumprelu")
    y2 = ev_exp.forward(x, "jumprelu")  # bf16-quantized weights
    scale = y1.abs().mean().clamp(min=1e-3).item()
    assert torch.allclose(y1, y2, rtol=2e-2, atol=2e-2 * scale)


def test_batchtopk_mode_l0_equals_k(run_dir):
    k = 3
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, k=k, dtype=torch.float32,
                                     chunk_tokens=16)
    torch.manual_seed(0)
    x = torch.randn(32, D_MODEL) * S_IN
    l0 = L0Accumulator()
    ev.forward(x, "batchtopk", l0_acc=l0)
    # BatchTopK selects exactly k*n entries per chunk; L0 counts the strictly
    # positive ones, so mean L0 <= k (== k when all selected entries are > 0).
    assert l0.l0 <= k + 1e-6
    assert l0.l0 > 0


def test_batchtopk_requires_k(run_dir):
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32)
    ev.k = None
    with pytest.raises(ValueError, match="k not set"):
        ev.forward(torch.randn(4, D_MODEL), "batchtopk")


def test_stats_plumbing(run_dir):
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32,
                                     chunk_tokens=8)
    torch.manual_seed(0)
    x = torch.randn(24, D_MODEL) * S_IN
    y_t = torch.randn(24, D_MODEL)
    l0, fc, ra = L0Accumulator(), FireCounter(ev.d_features), ReconAccumulator()
    y = ev.forward(x, "jumprelu", l0_acc=l0, fire_counter=fc, recon_acc=ra,
                   y_target=y_t)
    assert l0.n == 24 and fc.n_tokens == 24 and ra.n == 24
    assert int(fc.counts.sum()) == l0.active  # same nonzero accounting
    # ReconAccumulator saw exactly this forward's outputs.
    direct_sse = float((y_t.float() - y.float()).pow(2).sum())
    assert ra.sse == pytest.approx(direct_sse, rel=1e-5)


def test_encode_dense_shape_and_mode(run_dir):
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32)
    x = torch.randn(2, 5, D_MODEL) * S_IN
    f = ev.encode_dense(x)
    assert f.shape == (2, 5, ev.d_features)
    # matches jumprelu acts from forward path
    pre = x.reshape(-1, D_MODEL) @ ev.W_enc.T + ev.b_enc
    f_ref = pre * (pre > ev.threshold)
    assert torch.allclose(f.reshape(-1, ev.d_features), f_ref, atol=1e-5)


def test_unknown_mode_raises(run_dir):
    ev = EvalTranscoder.from_run_dir(run_dir, LAYER, dtype=torch.float32)
    with pytest.raises(ValueError, match="unknown mode"):
        ev.forward(torch.randn(4, D_MODEL), "relu")
