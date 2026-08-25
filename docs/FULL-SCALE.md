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
over a `window` of ±4 segments. Four things about that need refinement at scale:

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
   numbers in hand.
3. **Boundary false positives in `val_loss_continuity`** (C1 follow-up 1, `docs/PROGRESS.md` §4.0).
   At test scale the ±4 window is one-sided at series edges and causes FPs on segments 17–18. At
   reduced/paper scale m = 18, revisit whether this pattern persists and whether special boundary
   handling is needed.
4. **Stability of the 1.5× margin** (C1 follow-up 2, same section). At test scale displacement
   recall falls from 0.44 → 0.22 when thresholds swing 2.2× across seeds. Whether m = 18 and real
   corpus restore margin headroom is the measurement.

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

## G8. The 20-seed λ sweep and the frozen λ threshold (phase 3, task T10 / deviation D9)

**Now.** The data-subtraction bound λ is measured at test tier with a **single draw seed** per
(segment, mode, κ) arm and α = 1.0 on the tiny Shakespeare corpus. App G.3 specifies **20 random
seeds** and **α = 0.01** — neither is affordable or meaningful at test scale, so the test-tier run
shows only the qualitative Figure-7 direction (λ ≈ 0 at κ = 0, rising with κ). The λ *detection*
threshold (deviation D9: `max honest λ × THRESHOLD_MARGIN`, floored at `LAMBDA_FLOOR`) is calibrated
per run on run B's full loss grid, so — exactly like the z-thresholds in G7 — it depends on which
honest run drew it, and the honest λ has real per-segment spread (segment 1, trained from cold `W₀`,
sits around 0.13 while mid-training segments sit at 0).

**The run.** At reduced tier with α = 0.01 and the real corpus, sweep κ ∈ {0, 5, 50, 95}% across the
**20 seeds** App G.3 uses, and calibrate λ the same way the z-thresholds are calibrated in G7 (same
reduced-tier honest runs, differing only in `s_rand`). This gives λ error bars — the Figure-7
whiskers — and the honest-λ distribution the threshold must clear.

**Settles.** (1) Whether the test-tier λ values (e.g. resample_retained 0.00 → 0.63 → 1.00 across κ)
hold at α = 0.01 and real scale, or are α = 1.0 artifacts. (2) The frozen λ threshold and
`LAMBDA_FLOOR` for the paper run, so detection does not depend on the calibration draw. (3) Whether
`fewer_steps`'s non-monotonicity at κ = 95% (finding F11) survives at 1000-step segments, where 5% of
a segment is still hundreds of steps — far above the momentum horizon — so it very likely does not,
making F11 a small-scale artifact to note rather than a paper claim.

**Verify.** `results/<tier>/phase3-subtraction/lambda.csv` carries a `seed` column with 20 values
per arm, the `lambda_over_checkpoints` figure shows whiskers, and `summary.json` records the frozen
λ threshold and the run it came from.

---

## G9. Caveats parked at test tier (resolved-for-now)

The §5 caveats that are settled at test tier but whose *residual* is either a full-scale
measurement or a later phase. Each is marked "resolved for now" in `docs/PROGRESS.md` §5; this is
where the outstanding scale-work (if any) lives.

| caveat | disposition at test tier | residual (where it lives) |
|---|---|---|
| **C3** | ε is degenerate under strict determinism (honest error 0 ⇒ ε = floor) | the real calibrated ε is **G2** (realistic mode, GPU). |
| **C4** | `retrain_forward=False` matches the paper's single-segment attack; excluded segments are scored neither way, both branches implemented | none — faithful to the paper. |
| **C5** | retraining recall is over *examined* segments by design (App-A step 6 on chosen segments); `tampered_coverage` always reported | none — inherent to the expensive check. |
| **C6** | test pools are offline stand-ins | real OWT / Pile pools are **G3** (config-only swap). |
| **C7** | 3 `larger_batches` arms inexpressible at test scale, reported-as-skipped | all four combos exercised at paper granularity in the paper-exact run **G5**. |
| **C10** | `memorization_diagonal`'s margin<0 criterion is faithful and calibration-free (binary per segment) | whether to tune the untuned magnitude threshold is a scale question — fold into **G7**. |
| **C11** | shared-init interpolation slips a lone checkpoint (scale-fragile in *which*), but the union verdict rejects the arm anyway | detecting the slipped checkpoint itself is **phase 4** (data-order test) or retraining — not a full-scale run. |

C12 is already **G7**; C9 was resolved in phase 3 (T9); C1/C2/C8 are resolved in §5.

---

## Not on this list

Anything that can be answered at test scale belongs in `docs/PROGRESS.md` §7 instead. In
particular the two open C1 follow-ups (boundary false positives in `val_loss_continuity`, and
whether to keep the 1.5× calibration margin) remain laptop-sized decisions — G7 fixes the
parameters the *scaled* runs use, and does not stand in for either of them.
