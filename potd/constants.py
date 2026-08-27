"""Protocol parameters, statistical thresholds and run labels -- named once, used everywhere.

Two rules:

  * A number or label that more than one module needs, or that anyone might want to *tune*,
    belongs here. `grep` over this file is meant to answer "what did we pick, and why".
  * Nothing here is a paper value the Verifier must honour -- those come from a config
    (`potd/spec.py`) and are recorded in the transcript manifest. These are the defaults the
    paper leaves unspecified, so changing one changes a *choice we made*, not the method.

`docs/PROGRESS.md` §5b tracks which of these deviate from the paper and which are still open.
"""

from __future__ import annotations

import numpy as np

# --- corpus encoding ------------------------------------------------------------------
TOKEN_DTYPE = np.uint16  # what the data/*/prepare.py scripts write

# --- robust statistics ----------------------------------------------------------------
# Scale factor making the median absolute deviation a consistent estimator of sigma for a
# normal sample: 1 / Phi^-1(3/4). Not a tunable -- it is what makes a MAD comparable to a
# standard deviation, so a "z-score" built on it means what the name implies.
MAD_TO_SIGMA = 1.4826

# Floor on the MAD scale, relative to the neighbourhood level. A neighbourhood whose only
# spread *is* quantization noise would otherwise turn dust into arbitrarily large z-scores.
#
# Sizing. A displacement is the difference of two large accumulated weight vectors, so its
# relative error is not float32 epsilon but epsilon amplified by ||W|| / ||W_i - W_{i-1}||:
# the checkpoints are close together and stored coarsely relative to their own magnitude.
# That ratio is ~40 early in training and grows as the cosine schedule decays the step,
# reaching ~10^3 in a long run, which puts the noise at ~1e-4 relative rather than ~1e-7.
#
# This is a numerical guard, not a statistical threshold. Real segment displacements vary at
# the percent level -- three orders of magnitude above this floor -- so it binds only on a
# synthetic or perfectly regular series, which is exactly the case it exists to protect.
NOISE_RTOL = 1e-4

# --- Section 4.1 outlier detection ----------------------------------------------------
# The paper gives no z. 4.0 is the fallback when nothing has been calibrated; every
# experiment prefers `checks.calibrate_thresholds` on a held-out honest run instead.
Z_THRESHOLD = 4.0
# Neighbourhood size for the local median/MAD score: segments before and after the one
# under test, so a slow drift is not read as a spike.
OUTLIER_WINDOW = 4
# Calibrated threshold = max(honest statistic) * THRESHOLD_MARGIN, never below Z_FLOOR.
# Whether MARGIN should stay at 1.5 is open -- see caveat C1 in docs/PROGRESS.md.
THRESHOLD_MARGIN = 1.5
Z_FLOOR = 3.0

# --- Equation 1: the (epsilon, delta) reproducibility threshold -----------------------
EPSILON_MARGIN = 2.0
# Under strict determinism honest re-execution error is exactly 0, so epsilon collapses to
# this floor -- correct: in a bitwise-reproducible environment any deviation is evidence.
EPSILON_FLOOR = 1e-6

# --- run labels inside a phase's working directory ------------------------------------
# One vocabulary for every experiment, so a transcript directory name means the same thing
# in phase 1a, 1b and 2, and `evaluation.py` can key ground truth off it.
HONEST_RUN = "A"                        # the transcript under test, honestly produced
HOLDOUT_RUN = "B"                       # an independent honest run, for calibration only
GLUED_RUN = "glued"                     # Section 6 glue-ing attack output
SHADOW_INDEPENDENT = "B-independent"    # phase-2 shadow run, fresh initialization
SHADOW_SHARED = "B-shared-init"         # phase-2 shadow run, W_0 shared with HONEST_RUN
# Spellings of "this series is the honest one" that have appeared in result CSVs.
HONEST_LABELS = (HONEST_RUN, "honest", "HONEST")

# --- experiment -> phase directory ----------------------------------------------------
PHASE_OF = {"glue": "phase1a", "addition": "phase1b", "memorization": "phase2",
            "subtraction": "phase3", "reorder": "phase4", "init_spoof": "phase4b",
            "verify": "phase5", "detection_power": "analysis"}

# --- Appendix A.1 compute accounting (phase 5) ----------------------------------------
# The Verifier's cost is measured in FLOPs against the model's own per-token FLOP count
# (adapter.flops_per_token(), the PaLM 6N + 12LHQT figure). A forward-only (inference) pass costs
# this fraction of a training step's forward+backward -- exactly 1/3 under that formula, and the
# ratio the paper budgets inference at. Not a tunable; see potd/cost.py.
INFERENCE_FLOP_FRACTION = 1.0 / 3.0

# --- Section 6 data-addition attack ---------------------------------------------------
# How the Prover hides the extra data: more optimizer steps, or fatter batches.
ADDITION_MODES = ("extra_steps", "larger_batches")
# The paper's two arms: +50% from the same distribution, +5% from a different one.
ADDITION_FRACTIONS = {"same_dist": 0.50, "other_dist": 0.05}

# --- Section 6 data-subtraction attack ------------------------------------------------
# The Prover claims a full segment but trains on only (1 - kappa) of it. How it spends the
# reduced data is unspecified (ambiguity #3), so both conventions are reported:
#   resample_retained  keep the declared step count and batch size, refilling the segment's
#                      slots by cycling the retained subset in consumption order. Compute and
#                      weight-change stay ~unchanged; only the memorization signal moves.
#   fewer_steps        take proportionally fewer optimizer steps at the declared batch size.
SUBTRACTION_MODES = ("resample_retained", "fewer_steps")
# The paper's four subtraction rates kappa (Section 6 / App G.3).
SUBTRACTION_FRACTIONS = (0.0, 0.05, 0.5, 0.95)

# --- Appendix F memorization plots (figure-only) -------------------------------------
# The two quantile-fraction plots the paper draws over dM: F.2 is the fraction of a
# segment's points ABOVE the D_v median ("highlights the diagonal"), F.3 the fraction
# BELOW the D_v 10th percentile ("uniqueness of the matching diagonal segment"). These are
# the paper's App-F plot definitions, not tunables; the FBQ/lambda bound they anticipate is
# built in phase 3 (task T10).
APPENDIX_F_QUANTILES = ((0.5, "above"), (0.1, "below"))

# --- Section 4.2 lambda subtraction bound (phase 3) -----------------------------------
# lambda(Pi_i, p, W_i) = FBQ(Pi_i, p, W_i) / FBQ(D_v, p, W_i) estimates an upper bound on the
# fraction of segment i secretly dropped. The `subtraction_bound` check flags a segment whose
# lambda exceeds an honest-calibrated threshold (max honest lambda * THRESHOLD_MARGIN, floored),
# exactly as the z-thresholds are calibrated. LAMBDA_THRESHOLD is only the fallback used when
# nothing has been calibrated -- like Z_THRESHOLD, every experiment prefers the held-out value.
# SUBTRACTION_P is the quantile the detection flag uses; the raw lambda table reports both
# p in {0.1, 0.2} (App G.3). App G.3 also fixes alpha = 0.01 and 20 random seeds -- the
# 20-seed sweep is a full-scale task (G8 in docs/FULL-SCALE.md), not a laptop run.
SUBTRACTION_P = 0.1
LAMBDA_THRESHOLD = 0.5
# Floor for the calibrated lambda threshold (max honest lambda * THRESHOLD_MARGIN, floored here).
# lambda lives on a 0..~2 scale, not the z-score scale, so it needs its own floor rather than
# Z_FLOOR (3.0, which lambda never reaches). This is a degeneracy guard against an honest run whose
# lambda is ~0 -- analogous to EPSILON_FLOOR -- not a detection knob. Deviation D9 (docs/PROGRESS.md
# §5b): the paper gives no numeric lambda cut-off, so the calibration rule (margin, floor) is ours.
LAMBDA_FLOOR = 0.1

# --- Section 4.3 data-order test + reorder/substitution attack (phase 4a) -------------
# The reorder attack fabricates the claimed data order; these name its arms and the Appendix-B
# test's knobs. `random_perm` globally shuffles, `cyclic_shift` rotates the segments, `byte_edit`
# flips one byte of one datapoint (the Section-4.3 avalanche case). See attacks/reorder.py.
REORDER_KINDS = ("random_perm", "cyclic_shift", "byte_edit")
# The null success probability of Binomial(n_t, c): a coin flip, since above/below the dataset-wide
# median is 50/50 for data unrelated to the weights (Appendix B). Not a tunable -- it is what the
# null *is*.
ORDER_TEST_C = 0.5
# Significance level of the one-sided binomial `data_order` check (checks.data_order_check). A
# claimed ordering whose per-segment p-value does not clear this fails to beat random -> the segment
# is flagged (its weights do not match the claimed order). The paper prescribes the test but gives
# no cut-off; 0.05 is the conventional level, reported alongside the raw t/n_t and p-value so the
# statistic is always visible. Deviation D10 (docs/PROGRESS.md §5b): the level and the one-sided
# direction are ours, provisional -> task G7 (level + m-segment multiplicity).
ORDER_TEST_ALPHA = 0.05
# Default number of grid points per candidate segment for the test. None -> use every sampled point
# the candidate ordering assigns to the segment (the most powerful choice; with alpha = 1 that is
# the whole segment). A smaller n_t sub-samples the grid to show power growing with n_t (App B).
N_T_DEFAULT = None
# A small n_t sweep the experiment reports so the figure can show detection power vs n_t.
N_T_SWEEP = (10, 30, 60, 120)

# --- Section 4.3 initialization spoofing + Appendix-A step 3 init check (phase 4b) ----
# W_0 = G_r(s) is built on CPU then moved to the device, so an honest initialization is bit-exact;
# INIT_ATOL only absorbs float dust in the step-3 comparison (checks.init_check, and verify.py's
# step 3, which delegates to it). This is the same role EPSILON_FLOOR plays for Eq. 1 -- numerical
# hygiene, not a tuned detection threshold -- so it is NOT a Section-5b method deviation.
INIT_ATOL = 1e-6
# The two spoofing arms (attacks/fake_init.py). `perturbed` nudges the certified W_0 by delta*N(0,1)
# and is swept to bracket INIT_ATOL; `foreign_init` claims another run's G_r(s_foreign) wholesale.
INIT_SPOOF_KINDS = ("perturbed", "foreign_init")
# Perturbation magnitudes swept by the experiment, straddling INIT_ATOL (three below, four at/above),
# so the detection-vs-delta figure shows exactly where the exact comparison starts to bite.
INIT_PERTURBATION_DELTAS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
# s_rand for the foreign initialization: any value != the honest s_rand (test tier uses 0). One bit
# of difference avalanches the whole seed, so G_r(s_foreign) is unrelated to the certified W_0.
DEFAULT_FOREIGN_S_RAND = 1

# --- analysis: detection probability vs the Verifier's sampling fraction alpha --------
# NOT a phase and NOT a new detection method -- a *measurement* of our own runs (like the
# confusion tables, deviation D7), sweeping the paper's own cost knob alpha (protocol.alpha,
# App G.3) to read how each Section-4.x defense's detection probability grows with it. The
# experiment (potd/experiments/detection_power.py) computes one full LossGrid per transcript and
# sub-samples its rows for each alpha (no per-alpha forward pass), averaging detection over
# training seeds x random alpha-subsamples. Both recall (FN) and the honest false-positive rate
# (FP) are reported. See docs/PROGRESS.md.
#
# The alpha grid is log-spaced and chosen so alpha*k lands on round datapoint counts at the test
# tier's k = 240 (n_t in {1,2,4,8,15,30,60,120,240}); the low end is one datapoint per segment.
DETECTION_ALPHAS = tuple(n / 240 for n in (1, 2, 4, 8, 15, 30, 60, 120, 240))
# Training seeds averaged over. App G.3 uses 20; 8 is the tractable laptop default (raise via the
# runner's --seeds for paper parity -- the full 20-seed sweep is the GPU task family, G8).
DETECTION_SEEDS = 8
# Random alpha-subsamples per seed: the within-run Monte-Carlo that turns one transcript into a
# detection *probability* at each alpha.
DETECTION_SUBSAMPLES = 16
# The three scenarios whose detectors are alpha-limited, each a defense family vs the attack it
# catches: subtraction -> lambda bound + memorization; reorder -> App-B data-order; interpolation
# -> memorization diagonal. (displacement / init / retraining read full weights -> alpha-independent.)
DETECTION_SCENARIOS = ("subtraction", "reorder", "interpolation")
# Representative attack arms for the headline figures. kappa = 0.5 is the paper's bimodal middle
# rate (App F.4); the CSV records the swept alpha for these, other arms/kappas are a re-run away.
DETECTION_KAPPA = 0.5
DETECTION_REORDER_KIND = "random_perm"
DETECTION_INTERP_VARIANT = "shared_init"    # the Figure-5 "perfectly overlaps" regime (finding F8)
# Nominal local-CPU price for the resources ledger's cost column. Wall-time is the honest primary
# cost on a laptop; this only linearly re-prices it, so the reader can rescale to any machine rate.
DETECTION_COST_USD_PER_HOUR = 0.10

# --- presentation ---------------------------------------------------------------------
BYTES_PER_MB = 1e6
