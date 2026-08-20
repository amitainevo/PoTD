# Full-scale (GPU) task list

What cannot be settled on a laptop, and what each run would settle. Everything here is **deferred,
not open**: the decision has been made, the compute has not been spent. `docs/PROGRESS.md` stays the
live document — this file exists so a GPU-shaped task is never confused with an unresolved one.

Cost estimates live in `docs/PROGRESS.md` §8; run labels and thresholds in `potd/constants.py`.

---

## G1. Real error bars on the retraining figure

**Now.** Every re-execution runs under `determinism="strict"`, so the four hardware-noise
replicates of a segment are bitwise identical and every Eq. 1 error is *exactly* the same number.
The retraining figure draws min–max whiskers across replicates and every whisker has **zero
width**. The figure is structurally the paper's Figure 6-right but that panel's headline feature —
"error bars across 4 random seeds" — carries no information in ours.

**The run.** Re-execute the phase-1b segments with `train.determinism: realistic`, which leaves the
paper's irreducible hardware noise `c ∼ C` in the loop, on a GPU where that noise is real rather
than simulated. Same experiment, same `--replicates 4`, no code change: `reexecution_errors`
already threads `hw_noise_replicate` through `trainer.reexecute_segment`.

**Settles.** Whether an honest segment's re-execution spread is small relative to the gap between
honest and attacked — i.e. whether Eq. 1 separates them at all outside a bitwise-reproducible
environment. Everything Phase 1 reports about retraining is currently qualitative for this reason.

**Verify.** The whiskers on `results/<tier>/phase1b-addition/figures/retraining-*.png` are visible,
and `summary.json`'s `epsilon_calibration_errors` are not all `0.0`.

## G2. A non-degenerate ε

**Now.** `calibrate_epsilon` takes `max(honest errors) × margin`, floored at `EPSILON_FLOOR`.
Under strict determinism the honest errors are all 0, so ε collapses to the floor 1e-6 for every
phase. That is the *correct* threshold in a bitwise-reproducible environment — any deviation is
evidence — but it is not the paper's quantity, and the enormous attacked-to-ε ratios in our
figures are an artifact of it, not a measurement of detectability. Caveat C3.

**The run.** G1's run produces this for free: ε becomes `max(honest re-execution error) × margin`
over a real noise distribution.

**Settles.** Caveat C3, and with it the only sense in which our retraining recall is comparable to
the paper's. Also gives `EPSILON_MARGIN` (currently 2.0) something to be judged against.

**Verify.** ε in `summary.json` is well above `EPSILON_FLOOR`, and the honest and attacked
populations are reported with their separation in units of ε rather than as "0 vs large".

## G3. Reduced-tier corpora and the real reserve pools (task T3)

Test-tier pools are offline stand-ins (caveat C6): `same_dist` is Shakespeare's `val.bin` and
`other_dist` is this repo's own Python source. The paper adds OpenWebText and the Pile's GitHub
component. Needs `data/openwebtext_slice/`, `data/openwebtext_reserve/`, `data/pile_github/` —
a config-only change once the bytes exist, per `potd/paths.py`.

## G4. DDP data-consumption invariance (task T4)

The claim that a segment consumes exactly `Π_i` regardless of world size is unit-tested against a
simulated sharding, never against real multi-GPU. A Verifier on different hardware re-executing a
segment is the entire premise of Eq. 1, so this wants one real multi-node check.

## G5. The paper-exact end-to-end run (task T13)

GPT-2 124M on OpenWebText at the Appendix E schedule, m = 18, runs A and B. This is the only run
whose numbers are directly comparable to the article's. Note `docs/PROGRESS.md` §5b first: the
LR-normalized statistics (D1) make the weight-change and val-loss numbers non-comparable to
Figures 4 and 6 unless the raw columns are used, which every CSV already carries.

## G6. Transcript size (task T15)

19 checkpoints × ~1.5 GB (model + Adam) ≈ 28 GB per run at 124M. `potd prune` exists and is not
yet wired into the experiment runners; at test scale nobody notices, at paper scale it decides
whether a phase fits on disk.

## G7. Fix the calibration parameters once, at reduced tier (caveat C12, deviation D3)

**Now.** The paper gives no numeric threshold for the §4.1 outlier checks, so the thresholds are
calibrated per run from an honest reference: `max|z| × THRESHOLD_MARGIN`, floored at `Z_FLOOR`,
over a `window` of ±4 segments. Two things about that are unsettled and neither can be settled on a
laptop:

1. **Which run is the reference.** Phase 2 calibrates on run B, which is also the glue source and
   the interpolation target — measured harmless at test tier (`docs/PROGRESS.md` §4.1) but harmless
   *by measurement*, not by construction. Phase 1a shares the arrangement; phase 1b trains its own
   held-out run. The candidates are: keep B, use a dedicated fourth run, or share one reference run
   across phases.
2. **The noise underneath the margin.** At m = 8 the calibrated displacement threshold swings
   **2.2×** across honest seeds (4.23 → 9.47), because a max over m segments is a high-variance
   statistic — so at test scale the seed dominates the 1.5× margin rather than the other way round.
   Whether m = 18 and a real corpus damp that is the measurement; if they do not, the rule wants
   replacing with something less brittle than a max, which is a method decision to take with the
   numbers in hand. The related laptop-sized question (C1 follow-up 2 in `docs/PROGRESS.md` §4.0,
   which holds a red phase-1b claim test) is settled at test scale and is **not** deferred here;
   G7 only fixes what the scaled runs use.

**The run.** One reduced-tier pass, *before* the paper-exact run: several honest runs at reduced
scale differing only in `s_rand`, calibrated each way, so the threshold spread and the
reference-run choice are both visible at a scale where m = 18 and the corpus is real.

**Settles.** The calibration parameters — reference run, margin, window — are then **fixed** and
carried into the paper-exact run rather than re-derived there, so the paper-tier numbers do not
depend on which honest run happened to draw that run's calibration. Closes caveat C12 and makes
deviation D3 a stated constant instead of a per-run accident.

**Needs, before the paper run.** Plumbing to *supply* thresholds rather than only calibrate them:
`checks.resolve_threshold` already accepts a per-check dict, but `--no-holdout-calibration` is the
only CLI route and it swaps in a single fixed scalar. Small, and deliberately not built yet — the
reduced-tier pass decides what form the frozen parameters take.

**Verify.** `summary.json` records the frozen values and the run they came from, and the
paper-tier run reports the same thresholds as the reduced-tier calibration pass.

---

## Not on this list

Anything that can be answered at test scale belongs in `docs/PROGRESS.md` §7 instead. In
particular the two open C1 follow-ups (boundary false positives in `val_loss_continuity`, and
whether to keep the 1.5× calibration margin) remain laptop-sized decisions — G7 fixes the
parameters the *scaled* runs use, and does not stand in for either of them.
