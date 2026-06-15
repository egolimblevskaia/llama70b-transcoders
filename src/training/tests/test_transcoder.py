"""CPU unit tests for SkipTranscoder: BatchTopK (incl. ties), decoder init,
threshold EMA, auxk loss."""

import torch

from src.training.transcoder import SkipTranscoder

D_MODEL, D_FEATURES, K = 16, 64, 4


def make_tc(k=K, **kw):
    torch.manual_seed(0)
    return SkipTranscoder(D_MODEL, D_FEATURES, k, **kw)


# ------------------------------------------------------------------ BatchTopK
def test_batch_topk_selects_exactly_k_times_n():
    tc = make_tc()
    preacts = torch.rand(10, D_FEATURES)
    acts, values, indices = tc.batch_topk_mask(preacts)
    assert indices.numel() == K * 10
    assert acts.shape == preacts.shape
    # Every selected value >= every unselected value (allowing ties).
    sel_mask = torch.zeros(preacts.numel(), dtype=torch.bool)
    sel_mask[indices] = True
    assert values.min() >= preacts.reshape(-1)[~sel_mask].max()


def test_batch_topk_ties_at_cutoff():
    tc = make_tc(k=2)
    # 3 tokens, k=2 -> 6 selected; construct 8 entries tied at the cutoff value.
    preacts = torch.full((3, D_FEATURES), 0.5)
    preacts[0, :3] = 1.0  # 3 clear winners
    # Remaining 3 selections must come from the 0.5 ties; exactly 6 selected.
    acts, values, indices = tc.batch_topk_mask(preacts)
    assert indices.numel() == 6
    assert (values >= 0.5).all()
    assert (acts != 0).sum() == 6


def test_batch_topk_is_cross_token():
    """One token may claim more than k slots (the point of BatchTopK)."""
    tc = make_tc(k=2)
    preacts = torch.zeros(4, D_FEATURES)
    preacts[0, :8] = torch.arange(8, 0, -1).float()  # token 0 dominates
    acts, _, _ = tc.batch_topk_mask(preacts)
    assert (acts[0] != 0).sum() == 8  # all 4*2 selections on token 0
    assert (acts[1:] != 0).sum() == 0


def test_batch_topk_gradients_flow_only_through_selected():
    tc = make_tc(k=1)
    preacts = torch.rand(5, D_FEATURES, requires_grad=True)
    acts, _, indices = tc.batch_topk_mask(preacts)
    acts.sum().backward()
    grad = preacts.grad.reshape(-1)
    sel = torch.zeros_like(grad, dtype=torch.bool)
    sel[indices] = True
    assert (grad[sel] == 1).all()
    assert (grad[~sel] == 0).all()


# --------------------------------------------------------------- decoder init
def test_decoder_init_unit_norm_encoder_transpose():
    tc = make_tc()
    norms = tc.W_dec.data.norm(dim=1)
    assert torch.allclose(norms, torch.ones(D_FEATURES), atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(tc.W_dec.data, tc.W_enc.data, dim=1)
    assert torch.allclose(cos, torch.ones(D_FEATURES), atol=1e-5)
    assert (tc.W_skip.data == 0).all()
    assert (tc.b_enc.data == 0).all() and (tc.b_dec.data == 0).all()


def test_init_from_data_centers_preacts():
    tc = make_tc()
    x_mean = torch.randn(D_MODEL)
    y_mean = torch.randn(D_MODEL)
    tc.init_from_data(x_mean, y_mean)
    pre = x_mean @ tc.W_enc.data.T + tc.b_enc.data
    assert torch.allclose(pre, torch.zeros(D_FEATURES), atol=1e-5)
    assert torch.allclose(tc.b_dec.data, y_mean)


# -------------------------------------------------------------- threshold EMA
def test_threshold_ema_first_then_decay():
    tc = make_tc(threshold_ema_decay=0.9)
    ids = torch.tensor([3, 3, 7])
    vals = torch.tensor([2.0, 4.0, 1.0])
    tc._update_thresholds(vals, ids, batch_threshold=vals.min())
    # First observation copies the per-chunk min for each feature.
    assert tc.threshold_ema[3] == 2.0 and tc.threshold_ema[7] == 1.0
    assert tc.threshold_global == 1.0
    assert tc.threshold_seen[3] and tc.threshold_seen[7]
    assert not tc.threshold_seen[0]

    tc._update_thresholds(
        torch.tensor([3.0]), torch.tensor([3]), batch_threshold=torch.tensor(3.0)
    )
    assert torch.isclose(tc.threshold_ema[3], torch.tensor(0.9 * 2.0 + 0.1 * 3.0))
    assert tc.threshold_ema[7] == 1.0  # untouched: feature 7 did not fire
    assert torch.isclose(tc.threshold_global, torch.tensor(0.9 * 1.0 + 0.1 * 3.0))


# -------------------------------------------------------------------- forward
def test_forward_l0_and_fvu():
    tc = make_tc()
    x = torch.randn(32, D_MODEL)
    y = torch.randn(32, D_MODEL)
    out = tc(x, y)
    assert 0 <= float(out.l0) <= K
    assert float(out.fvu) >= 0
    assert out.did_fire.shape == (D_FEATURES,)
    assert float(out.auxk_loss) == 0  # no dead_mask given


def test_forward_auxk_with_dead_mask():
    tc = make_tc()
    x = torch.randn(32, D_MODEL)
    y = torch.randn(32, D_MODEL)
    dead = torch.ones(D_FEATURES, dtype=torch.bool)
    out = tc(x, y, dead_mask=dead)
    assert torch.isfinite(out.auxk_loss) and float(out.auxk_loss) > 0


def test_dead_counters():
    tc = make_tc()
    fired = torch.zeros(D_FEATURES, dtype=torch.bool)
    fired[5] = True
    tc.update_fired_counters(fired, tokens_in_step=100)
    mask = tc.dead_mask(50)
    assert not mask[5] and mask[0]
    assert mask.sum() == D_FEATURES - 1


# ----------------------------------------------- auxk backward (L70 crash fix)
def test_auxk_path_forward_and_backward_with_dead_features():
    """The auxk dead-feature revival branch must run forward AND backward
    without error. Regression test for the 2026-06-13 illegal-memory-access:
    embedding_bag's backward crashed the first time dead features appeared.
    The dense scatter+matmul replacement must produce finite grads."""
    tc = make_tc(k=4)
    torch.manual_seed(1)
    x = torch.randn(32, D_MODEL)
    y = torch.randn(32, D_MODEL)
    # Mark a handful of features dead (mimics the first dead features appearing).
    dead = torch.zeros(D_FEATURES, dtype=torch.bool)
    dead[[3, 17, 40, 55]] = True
    out = tc(x, y, dead_mask=dead)
    assert out.auxk_loss.item() > 0 and torch.isfinite(out.auxk_loss)
    loss = out.fvu + tc_auxk_alpha() * out.auxk_loss
    loss.backward()
    for n, p in tc.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {n}"


def test_auxk_single_dead_feature_edge_case():
    """num_dead=1 (k_aux clamps to 1) must not crash forward or backward."""
    tc = make_tc(k=4)
    torch.manual_seed(2)
    x, y = torch.randn(16, D_MODEL), torch.randn(16, D_MODEL)
    dead = torch.zeros(D_FEATURES, dtype=torch.bool)
    dead[7] = True
    out = tc(x, y, dead_mask=dead)
    (out.fvu + out.auxk_loss).backward()
    assert torch.isfinite(out.auxk_loss)


def tc_auxk_alpha():
    return 0.03125
