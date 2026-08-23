"""Paper claims for phase 3: Section 4.2 lambda bound vs the data-subtraction attack (Figure 7).

Raw numbers in results/<tier>/phase3-subtraction/. The assertions test the *direction* the paper
claims -- lambda ~ 0 at kappa = 0, rising with kappa, bimodal dM at kappa = 50% -- never a hard-coded
figure value. The fixture attacks the middle segment only (one position of the CLI's three) to keep
the run fast; coverage across positions is the CLI's job.
"""

from __future__ import annotations

import numpy as np
import pytest

from potd import paths
from potd import spec as spec_mod
from potd.experiments import subtraction as se

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("subtraction-test")
SEGMENT = 10                      # paper_positions(18) = [1, 10, 18]; the middle
MODES = ("resample_retained", "fewer_steps")
P = 0.1


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase3")
    return se.run(spec, workdir, positions=[SEGMENT], p_flag=P, replicates=1,
                  epsilon_replicates=2)


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


@pytest.fixture(scope="module")
def summary(experiment):
    return experiment["summary"]


# -- C10: lambda is a tight bound for an honestly trained segment -------------------------

def test_lambda_is_near_zero_at_kappa_zero(tables):
    """kappa = 0 is honest: nothing dropped, so the bound is tight (~0)."""
    for mode in MODES:
        lam = se.lambda_by_kappa(tables, mode, P, SEGMENT)
        assert lam[0.0] < 0.25, f"{mode}: lambda={lam[0.0]:.3f} at kappa=0 is not tight"


# -- C11: lambda rises with kappa and provides no bound above 0 --------------------------

def test_lambda_rises_monotonically_under_resample_retained(tables):
    """resample_retained holds the step count fixed, so more subtraction means more dropped mass and
    lambda rises monotonically -- the clean kappa sweep of the paper's Figure 7."""
    lam = se.lambda_by_kappa(tables, "resample_retained", P, SEGMENT)
    series = [lam[k] for k in sorted(lam)]
    assert series == sorted(series), f"lambda not monotone in kappa: {series}"
    assert lam[0.95] > lam[0.0] + 0.3, f"lambda barely moved ({lam})"


def test_lambda_provides_no_tight_bound_for_large_subtraction(tables):
    """At kappa = 95% lambda is far from 0 -- the "no upper bound" regime of Figure 7."""
    for mode in MODES:
        lam = se.lambda_by_kappa(tables, mode, P, SEGMENT)
        assert lam[0.95] > 0.5, f"{mode}: lambda={lam[0.95]:.3f} at kappa=95% is implausibly tight"


def test_fewer_steps_couples_subtraction_to_the_training_amount(tables):
    """Finding (ambiguity #3): the two step conventions are not interchangeable. `fewer_steps` cuts
    the optimizer-step count with kappa, so at kappa=95% the segment trains for only a few steps --
    below Adam's momentum horizon (F6) -- and the memorization signal weakens for *everyone*, so
    lambda stops rising and turns non-monotone. `resample_retained`, which holds the step count fixed,
    keeps rising. Reported, not corrected: the paper does not fix the convention."""
    resample = se.lambda_by_kappa(tables, "resample_retained", P, SEGMENT)
    fewer = se.lambda_by_kappa(tables, "fewer_steps", P, SEGMENT)
    assert resample[0.95] >= resample[0.5] - 1e-9          # fixed steps: still rising
    assert fewer[0.95] < fewer[0.5]                        # fewer steps: coupling turns it over


# -- C12: at kappa = 50% the claimed segment's dM is bimodal, and lambda tracks the left mode

def test_delta_m_is_bimodal_under_fifty_percent_subtraction(tables):
    """The dropped points never memorized, so they sit at the D_v level while the retained ones
    rise: two separated modes over the *claimed* segment."""
    config = f"seg{SEGMENT}-kappa50-resample_retained-d0"
    retained = np.array(se.distribution(tables, config, "retained"))
    dropped = np.array(se.distribution(tables, config, "dropped"))
    val = np.array(se.distribution(tables, config, "val"))
    assert retained.size and dropped.size and val.size
    # the two modes are separated: retained memorizes (higher dM), dropped sits with D_v
    assert retained.mean() > dropped.mean() + retained.std()
    assert abs(dropped.mean() - val.mean()) < abs(retained.mean() - val.mean())


def test_lambda_is_a_loose_upper_bound_at_fifty_percent(tables):
    """lambda >= kappa (an *upper* bound), so at kappa = 50% both conventions put lambda at or above
    0.5 -- higher under fewer_steps, where the retained points are under-trained too."""
    for mode in MODES:
        lam = se.lambda_by_kappa(tables, mode, P, SEGMENT)
        assert 0.4 <= lam[0.5] <= 1.15, f"{mode}: lambda={lam[0.5]:.3f} does not track kappa=0.5"


# -- detection accounting: false negatives *and* false positives -------------------------

def test_every_subtraction_arm_is_rejected_and_honest_is_accepted(summary):
    verdicts = summary["verdicts"]
    # honest baseline: nothing flags it (out-of-sample false-positive control)
    assert not summary_flagged(verdicts, "A"), "honest baseline was flagged"
    for label, v in verdicts.items():
        if label == "A":
            continue
        kappa = kappa_of(label)
        if kappa == 0.0:
            assert not v["detected"], f"{label}: kappa=0 negative control was flagged"
        else:
            assert v["detected"], f"{label}: subtraction at kappa={kappa} slipped through"


def test_lambda_is_the_cheap_detector_for_resample_retained(summary):
    """resample_retained keeps compute and weight-change ~unchanged, so the lambda bound is the
    inference-only signal that catches it (retraining also does, at gradient cost)."""
    v = summary["verdicts"][f"seg{SEGMENT}-kappa50-resample_retained-d0"]
    assert "subtraction_bound" in v["flagged_by"]


def test_the_lambda_threshold_was_calibrated_out_of_sample(summary):
    used = summary["z_thresholds_used"]
    assert isinstance(used, dict) and "subtraction_bound" in used
    assert summary["calibrated_on_holdout"] is True


# -- C9 / T9: the memorization test is blind to data addition -----------------------------

@pytest.fixture(scope="module")
def addition_control(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase3-c9")
    return se.memorization_vs_addition(spec, workdir, segment=SEGMENT, reuse=False)


def test_memorization_cannot_detect_data_addition(addition_control):
    """Caveat C9: the added data is undisclosed (not in D), so the claimed segment still memorizes
    and its diagonal peak stays at W_i. Memorization does not flag addition -- which is why phase 1b
    catches addition with the Section 4.1 tools, not this one. Both the honest and the addition-
    attacked segment hit the diagonal at their own checkpoint."""
    assert addition_control["honest"]["hit"] is True
    assert addition_control["addition"]["hit"] is True, (
        "memorization flagged an addition attack it is supposed to be blind to")
    assert addition_control["addition"]["argmax_checkpoint"] == SEGMENT


# -- helpers -----------------------------------------------------------------------------

def kappa_of(label: str) -> float:
    for part in label.split("-"):
        if part.startswith("kappa"):
            return int(part[len("kappa"):]) / 100.0
    raise ValueError(label)


def summary_flagged(verdicts: dict, label: str) -> bool:
    return bool(verdicts[label].get("flagged_by"))
