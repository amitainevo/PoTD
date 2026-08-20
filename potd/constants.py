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
PHASE_OF = {"glue": "phase1a", "addition": "phase1b", "memorization": "phase2"}

# --- Section 6 data-addition attack ---------------------------------------------------
# How the Prover hides the extra data: more optimizer steps, or fatter batches.
ADDITION_MODES = ("extra_steps", "larger_batches")
# The paper's two arms: +50% from the same distribution, +5% from a different one.
ADDITION_FRACTIONS = {"same_dist": 0.50, "other_dist": 0.05}

# --- presentation ---------------------------------------------------------------------
BYTES_PER_MB = 1e6
