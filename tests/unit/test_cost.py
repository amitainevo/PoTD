"""Unit tests for the Appendix A.1 compute accounting (potd/cost.py).

Pure arithmetic -- no training. Verifies the FLOP rate, the ledger's accumulation, and that the
per-step breakdown sums to the reported total. Makes no comparison to the paper's 1.3%.
"""

from __future__ import annotations

import pytest

from potd import constants, registry
from potd import cost as cost_mod
from potd.spec import ModelSpec
from potd.verify import window_checkpoints


def test_flops_per_token_matches_palm_formula():
    ms = ModelSpec(n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=50304, bias=False)
    adapter = registry.build_model(ms, device="cpu")
    N = adapter.num_params(non_embedding=True)
    L, H, Q, T = 2, 2, 64 // 2, 64
    assert adapter.flops_per_token() == 6 * N + 12 * L * H * Q * T


def test_inference_is_one_third_of_training():
    assert cost_mod.INFERENCE_FLOP_FRACTION == pytest.approx(1.0 / 3.0)
    led = cost_mod.ComputeLedger(train_flops_per_token=30, block_size=1)
    assert led.infer_flops_per_token == pytest.approx(10.0)


def test_ledger_accumulation_and_percentage():
    led = cost_mod.ComputeLedger(train_flops_per_token=3, block_size=2)  # infer/token = 1.0
    led.set_prover_tokens(1000)                       # prover_flops = 1000 * 3 = 3000
    led.add_inference("4a", 10, checkpoints=5)        # 50 passes -> 100 tokens -> 100 flops
    led.add_inference("4d", 4, checkpoints=2)         # 8 passes  -> 16 tokens  -> 16 flops
    led.add_training("6", 20)                         # 20 passes -> 40 tokens  -> 120 flops (x3)
    led.add_hashes(7)

    assert led.inference_passes == {"4a": 50, "4d": 8}
    assert led.training_passes == {"6": 20}
    assert led.hash_count == 7
    assert led.verifier_flops == pytest.approx(100 + 16 + 120)
    assert led.prover_flops == pytest.approx(3000)
    assert led.verifier_pct == pytest.approx(100.0 * 236 / 3000)

    rows = {r["step"]: r for r in led.step_rows()}
    # the per-step FLOPs sum to the TOTAL row
    assert rows["TOTAL"]["flops"] == pytest.approx(sum(rows[s]["flops"] for s in ("4a", "4d", "6")))
    assert rows["4a"]["inference_passes"] == 50
    assert rows["6"]["training_passes"] == 20
    assert rows["TOTAL"]["pct_of_training"] == pytest.approx(led.verifier_pct)


def test_zero_prover_gives_nan_pct_not_crash():
    led = cost_mod.ComputeLedger(train_flops_per_token=1, block_size=1)
    led.add_inference("4a", 1)
    import math
    assert math.isnan(led.verifier_pct)


def test_window_checkpoints_shape_and_4a_count():
    m, beta = 4, 2
    windows = [window_checkpoints(i, beta, m) for i in range(1, m + 1)]
    assert windows[0] == [0, 1, 2, 3]
    assert windows[1] == [0, 1, 2, 3, 4]
    assert windows[-1] == [2, 3, 4]
    # Every window must include W_{i-1} and W_i so dM at W_i is defined and has a neighbour.
    for i, w in zip(range(1, m + 1), windows):
        assert i in w and (i - 1) in w
        assert len(w) >= 3

    # The 4a inference count a ledger would record is sum(window x points_per_grid).
    points_per_grid = 80  # e.g. 40 segment points + 40 D_v points at alpha = 1.0
    led = cost_mod.ComputeLedger(train_flops_per_token=1, block_size=1)
    for w in windows:
        led.add_inference(cost_mod.STEP_MEMORIZATION, points_per_grid, checkpoints=len(w))
    assert led.inference_passes[cost_mod.STEP_MEMORIZATION] == sum(len(w) for w in windows) * points_per_grid


def test_beta_zero_still_gives_a_usable_window():
    # A degenerate beta is clamped up so the diagonal test always has W_{i-1} and W_i.
    w = window_checkpoints(2, 0, 4)
    assert 1 in w and 2 in w
