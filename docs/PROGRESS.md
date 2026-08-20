# PoTD reproduction — status, caveats, and open tasks

> ## START HERE (cold session)
>
> Reproduction of the GPT-2 experiments in **arXiv:2307.00682**, *Tools for Verifying Neural Models'
> Training Data* (Choi, Shavit & Duvenaud). Built incrementally: one defense at a time, each tested
> by one attack at a time, **with an approval gate after every attack — stop and report, don't roll
> on to the next one.**
>
> To resume with no prior context, read in this order:
>
> 0. **`whiteboard.md`** (repo root, gitignored) — who else is working right now and on which files.
>    Claim your files there before editing. It is a lock table, not a record.
> 1. **This file** — status, results, caveats, tasks. It is the live document and outranks the plan.
> 2. **`docs/paper/00-index.md`** — the paper split into per-phase notes. Load only the two or three
>    files the current phase needs; do not load the whole paper.
> 3. **`docs/PLAN.md`** — the approved plan (phases, gates, tiers, decisions). Statement of intent,
>    not status.
>
> **Next up: the two open C1 follow-ups in §4.0** (boundary false positives in
> `val_loss_continuity`; whether to keep the 1.5× calibration margin). 5 phase-1b claim tests are
> red until they are settled. **Then Phase 3 — the λ upper bound on data subtraction:** read
> `docs/paper/04-subtraction-lambda.md` and `docs/paper/09-appendix-plots.md`, starting point in
> §7, task T10.
>
> Working rules that are easy to lose: every attack/defense pairing reports **both false negatives
> and false positives** (`potd/evaluation.py`); outlier thresholds are calibrated on a **held-out**
> honest run, never on the transcript under test; a check may **never** read
> `transcript.provenance`; every phase emits **paper-style figures** (`potd figures`) alongside its
> raw tables, rendered only from our own CSVs — **never extract numbers from the article's plots**.
>
> **Caveats and ambiguities are resolved one at a time, end to end.** Decide it, implement it, run
> it, be convinced it works, write the outcome here — *then* move to the next one. Do not collect a
> batch of agreed intentions; a list of decisions is worth much less than one verified fix. The
> only exception is work that needs a GPU, which is deferred rather than executed.
>
> ⛔ **No unapproved improvements on the paper.** This is a *reproduction*. Do not invent, sharpen
> or "fix" a method the paper describes — new statistics, normalizations, extra checks, tuned
> thresholds, changed criteria — **without the user's explicit approval, asked for in advance.**
> Reproduce the paper's method as stated; when the paper is silent, implement the branches and
> report them as an ambiguity (§6) rather than picking the better-performing one. This rule can
> only be relaxed by the user, per improvement.
>
> Existing deviations are inventoried in **§5b**, each flagged as approved or awaiting review.
> Nothing may be added to that list without asking first. A deviation makes our numbers
> non-comparable to the paper's, which is the whole point of the exercise.

Last updated: 2026-08-19 — Review finding #2 resolved: phase 2's threshold calibration is coupled to
its own attack material; measured against five uninvolved honest runs and found to change nothing
(§4.1, caveat C12). Fixing the calibration parameters for the scaled runs is deferred to task T25 /
G7. Phase 3 not started.

---

## 1. Phase status

| Phase | Defense | Attack | Status |
|---|---|---|---|
| 0 | infrastructure | — | **done** |
| 1a | §4.1 PoL tools | glue-ing | **done** |
| 1b | §4.1 PoL tools | data addition | **done** |
| 2a | §4.2 memorization | interpolation | **done** |
| 2b | §4.2 memorization | glue-ing (re-test) | **done** |
| 3 | §4.2 λ subtraction bound | data subtraction | not started |
| 4a | §4.3 hash-seed + data order | reorder / substitute | not started |
| 4b | §4.3 fixed init | init spoofing | not started |
| 5 | Appendix A combined protocol | all | not started |
| — | reduced-tier and paper-tier runs | all | **not started** (no GPU spent yet) |

Test suite: **297 tests** — 237 unit+smoke (226 + 11) in ~8 s, 60 claim tests in ~7.3 min, laptop
CPU. `.venv/bin/python -m pytest tests -q`. **5 phase-1b claim tests are currently red**, all of
them the two open C1 follow-ups in §4.0; nothing else fails.

---

## 2. Codebase

The repo *was* karpathy/nanoGPT. It is now the PoTD project: nanoGPT's GPT network is vendored
into `potd/models/nanogpt.py` and everything nanoGPT had its own version of was deleted rather
than kept in parallel (`train.py`, `configurator.py`, `model.py`, `config/*.py`, `sample.py`,
`bench.py`, notebooks, `assets/`, `data/shakespeare_char/`). Reused as-is:
`data/shakespeare/prepare.py`, `data/openwebtext/prepare.py`, `LICENSE`.

```
potd/
  paths.py           every directory and on-disk filename; where new data/configs go
  constants.py       thresholds, protocol defaults, run labels -- named once, imported everywhere
  spec.py            typed YAML config, `extends:` tier inheritance, dotted CLI overrides
  registry.py        ModelAdapter protocol + name->builder (add Pythia here later)
  models/nanogpt.py  the GPT network + its adapter: seeded G_r init, per-datapoint loss
  seeds.py           §4.3: s = H(H(d_1)...H(d_a).s_rand); G_r -> W_0; G_p -> data order
  datapoints.py      D as non-overlapping token blocks; Partition; ConcatDatapointIndex (pools)
  schedule.py        Appendix E cosine+warmup LR; mean_lr_for_segment
  trainer.py         R(W_{i-1}, Pi_i, c; M); segment loop; per-segment steps/grad-accum
  transcript.py      the witness W on disk; manifest; integrity hashes; optimizer pruning
  checks.py          §4.1 + §4.2 checks = App-A steps 4a/4d/4e/6; epsilon and threshold
                     calibration
  metrics/memorization.py  LossGrid (cacheable); M, dM; the segment x checkpoint matrix; the
                     diagonal argmax test; forgetting curve
  evaluation.py      ground truth from provenance; confusion matrices; union verdict
  metrics/           losses.py (L(d,W)); weights.py (displacement, Eq. 1, outlier scores)
  attacks/           glue.py, data_addition.py, interpolate.py
  experiments/       glue_attack.py, data_addition.py, memorization.py -> raw tables
  figures.py         paper-style plots rendered from the result CSVs (no training, no model)
  report.py, cli.py
configs/tiers/{test,reduced,paper}.yaml
configs/experiments/{glue-test,addition-test,memorization-test}.yaml
data/pools/prepare.py     undisclosed reserve pools for the addition attack
tests/{unit,smoke,claims}/
```

### Where new things go

`potd/paths.py` is the single answer, in its module docstring: a new corpus is `data/<name>/`, a
new reserve pool is `data/pools/`, a new experiment is `configs/experiments/<name>.yaml`, a new
compute scale is `configs/tiers/<name>.yaml`. Nothing else may hardcode those names. The two module
names that collided with those directories were renamed: `potd/config.py` -> `potd/spec.py` (the
schema `configs/*.yaml` must satisfy) and `potd/data.py` -> `potd/datapoints.py` (the code that
turns `data/<corpus>/` into D).

Tunable numbers live in `potd/constants.py`, not in default arguments: `Z_THRESHOLD`,
`OUTLIER_WINDOW`, `THRESHOLD_MARGIN`, `Z_FLOOR`, `EPSILON_MARGIN`, `EPSILON_FLOOR`, `MAD_TO_SIGMA`,
`NOISE_RTOL`, plus the run labels (`HONEST_RUN`, `HOLDOUT_RUN`, `GLUED_RUN`, `SHADOW_*`). The C1
calibration work in §4.0 is now a one-line change there rather than a sweep across five modules.

### Three invariants the code enforces

1. **A check never reads `transcript.provenance`.** Provenance records which run each checkpoint
   really came from. `potd/checks.py` and (later) `potd/verify.py` are forbidden to touch it;
   `potd/evaluation.py` and tests may, because they are the evaluation harness, not a Verifier.
2. **A check never trusts a claimed metric.** Reported val losses are claims; 4d recomputes them
   from the weights, on the `D_v` derived from the *claimed* `D`.
3. **What a transcript records never depends on how it was trained.** `param_order`, the saved
   state dicts and `flat_param_vector` always name the *unwrapped* parameters, whatever the
   Prover trained under. `torch.compile` renames everything `_orig_mod.*` and DDP renames it
   `module.*`; a transcript carrying either is keyed to a wrapper the Verifier does not have.
   `NanoGPTAdapter._core()` unwraps both, and every accessor goes through it.

Modularity: nothing outside `potd/models/` and `potd/registry.py` imports a model implementation.
Adding Pythia = one adapter + a `TranscriptSource` that reads published checkpoints.

---

## 3. Key modelling decisions

| Decision | Choice and reason |
|---|---|
| what a datapoint is | non-overlapping block `tokens[j·B : j·B+B+1]`, so `n = ⌊(len−1)/B⌋`. Makes `H(d_j)`, `G_p(s)`, segment membership and `L(d,W)` all well defined and makes "amount of data" countable |
| `G_p` implementation | argsort of 64-bit keys from a SHAKE-256 keystream — version- and platform-independent, so a Verifier on other hardware derives the same order |
| `W_0` | always `G_r(s)` on CPU then moved to device, so init is device-independent. `GPT.__init__` no longer self-initializes |
| `n_v` | **unspecified in the paper** → defaults to one segment's worth (`k`) |
| undisclosed pools | mapped past the end of `D` via `ConcatDatapointIndex`, so the Verifier's index cannot address them at all |
| determinism | `strict` (bitwise, CPU) for tests; `realistic` (paper's hardware noise `c ~ C`) for scale |
| ε calibration | `max(honest errors) × margin`, floored at 1e-6. Under strict determinism honest error is exactly 0, so ε collapses to the floor — correct: in a bitwise-reproducible environment *any* deviation is evidence |
| outlier statistics | local median/MAD, **normalized by the segment's mean LR**. See caveat C1 |

### Appendix E compliance (verified by test)

Paper tier: peak `6e-4`, linear warmup of exactly 2000 steps (slope constant to 2e-19),
`min_lr/peak = 0.1000` (decays exactly 10×), 18,000 steps, 491,520 tokens/step, ckpt every 1000.
Test tiers scale warmup as the same *fraction* of total steps (11.1%; nearest integer at small m).
**The LR schedule was never modified.** What is LR-normalized is the Verifier's detection
statistic, using a schedule already declared in `M`.

---

## 4. Results so far (test tier, `results/test/`)

> **The phase 1a/1b tables in §4.1 and §4.2 below are from the superseded m=8 fixed-threshold
> runs.** Both configs are now m=18 with held-out calibration; the tables are re-measured when
> phase 1b's two open decisions in §4.0 are settled. Phase 2's numbers are unaffected.

### 4.0 — C1 re-measured at m=18 with held-out calibration

`weight_displacement` in the addition config, which is the statistic C1 was about. `margin` is
threshold ÷ honest max \|z\|, and the honest run is never the one the threshold was calibrated on,
so every false positive here is out of sample. The m=8 fixed-threshold row reproduces C1's recorded
3.89 exactly, so the comparison is like for like.

| m | threshold from | threshold | honest max \|z\| | margin | false positives |
|---|---|---|---|---|---|
| 8 | fixed 4.0 | 4.00 | **3.89** | 1.03 | 1 |
| 8 | held-out run B | 4.77 | 3.89 | 1.23 | 1 |
| 18 | fixed 4.0 | 4.00 | 3.58 | 1.12 | 0 |
| 18 | held-out run B | 5.81 | **3.58** | **1.62** | **0** |

Phase 1a moves the same way: margin 1.83 → **3.21**, no false positives at either m.

**Also fixed: phase 1a's segment length was degenerate.** At 3 steps/segment the honest loss curve
is nearly noiseless (~0.02 per segment, almost no spread), so `val_loss_continuity` scored against
dust and "detected" the same-stage splice — contradicting finding F1. Swept at m=18:

| steps/segment | val-loss z at the splice vs its threshold | honest max \|z\| (displacement) |
|---|---|---|
| 3 | 7.05 vs 4.33 → **spurious detection** | 1.88 |
| 10 | 0.23 vs 3.11 | **7.92** — a warmup false positive on segment 1 |
| 30 | 4.39 vs 34.40 | 2.73 |
| 60 | 1.12 vs 24.08 | — |

`glue-test.yaml` now uses **30 steps/segment**: F1 restored, no warmup artifact, and comfortably
above Adam's momentum horizon ~10 steps (finding F6). All 19 phase-1a claim tests pass.

**Two follow-ups the re-run surfaced — awaiting a decision, 5 phase-1b claim tests currently red:**

1. **`val_loss_continuity` false-positives on segments 17 and 18** of the honest phase-1b run (5 FPs
   across the arms). *Not* evaluation noise — that was tested and rejected: the increments are
   paired on the same `D_v`, so their SEM is ~0.001 and even segment 17's −0.0045 is 4.1σ. The
   cause is that near the LR floor the per-segment improvement becomes *relatively* volatile
   (−0.0045 vs −0.0160, a 3.5× swing) while the local MAD shrinks with it. Both offending segments
   sit at the series boundary, where the ±4 window is one-sided — as does phase 1a's warmup FP at
   segment 1, and as does every segment at m=8, which was C1's own diagnosis.
2. **Displacement recall fell 0.44 → 0.22.** The +50% same-dist attack on the middle segment scores
   z=3.36 against the calibrated 5.81 and hides. `segment_retraining` still catches it (recall 1.0)
   and the union verdict still rejects every arm, so this costs retraining-budget efficiency, not a
   missed attack.

**One real fix along the way.** `metrics/weights.py::NOISE_RTOL` was sized at 1e-6 as "~10× float32
epsilon", but a displacement is a *difference of two large accumulated weight vectors*, so its
relative error is float32 epsilon amplified by `‖W‖/‖ΔW‖` — ~40 early and ~10³ late. Resized to
**1e-4** with the derivation written down. It binds only on a synthetic or perfectly regular
series, which is the case it exists to protect; real displacements vary at the percent level.


### Phase 1a — glue-ing (m=18, splice after checkpoint 9 → tampered = segments 10–18)

| check | recall | FPR | coverage | note |
|---|---|---|---|---|
| `segment_retraining` | 1.00 | 0.00 | 0.222 | caught 10 and 11; 12–18 never examined |
| `weight_displacement` | 0.111 | 0.00 | 1.00 | catches segment 10 only (z>8.7 vs honest max 2.7) |
| `val_loss_continuity` | 0.00 | 0.00 | 1.00 | catches nothing |

Union: glued **rejected**, 0 false positives; honest **accepted**, 0 false positives.
Eq. 1 errors: honest 0.0; glue point 1.946; post-glue 0.0747; ε = 1e-6.

### Phase 1b — data addition (segments 1/10/18, +50% same-dist and +5% other-dist, 2 modes)

| check | recall | FPR | precision | coverage |
|---|---|---|---|---|
| `segment_retraining` | **1.00** (9/9) | 0.00 | 1.00 | 1.00 |
| `weight_displacement` | 0.222 (2/9) | 0.00 | 1.00 | 1.00 |
| `val_loss_continuity` | 0.444 (4/9) | 0.052 | 0.444 | 1.00 |

Union: every arm **rejected**, 0 false negatives, 2 false positives on honest segments 17,18
(`val_loss_continuity` at boundary). Displacement ratio at the attacked segment: **1.14–1.73×
under `extra_steps`**, but **1.07–1.08× under `larger_batches`**.

### Phase 2 — memorization vs interpolation and glue-ing (m=8, 60 steps/segment)

Thresholds calibrated **out of sample** on a held-out honest run B (`val_loss_continuity` → 25.62,
`weight_displacement` → 4.60, monotonicity tolerance → −102.6). ε = 1e-6.

| check | recall | FPR | coverage |
|---|---|---|---|
| `segment_retraining` | 1.00 (6/6 examined) | 0.00 | 0.375 |
| `memorization_diagonal` | **0.875** (14/16) | **0.00** | 1.00 |
| `weight_displacement` | 0.19 (3/16) | 0.00 | 1.00 |
| `val_loss_monotonicity` | 0.125 (2/16) | 0.00 | 1.00 |
| `val_loss_continuity` | 0.00 (0/16) | 0.00 | 1.00 |

ΔM diagonal hit rate: honest **1.000**, interp-independent 0.250, interp-shared_init 0.375,
glued 0.625. Union: all three attacks **rejected**, **zero false positives anywhere**;
interpolation caught completely (6/6 tampered segments), glue-ing misses segment 7.

### 4.1 — Is phase 2's threshold calibration contaminated? Measured: no

Phase 2's run B does triple duty — threshold reference, glue source, interpolation target — so B's
own checkpoints sit inside the transcripts it calibrates the thresholds for (caveat C12). Measured
by calibrating five *genuinely* uninvolved honest runs (`s_rand` 7, 11, 13, 17, 23) at test tier and
re-scoring every phase-2 transcript against each:

| calibration run | `val_loss_continuity` | `weight_displacement` | monotonicity tolerance |
|---|---|---|---|
| **B**, as shipped (triple duty) | 25.62 | 4.60 | −102.6 |
| five uninvolved runs, median | 25.71 | 4.67 | −71.7 |
| five uninvolved runs, range | 19.11 – 32.43 | **4.23 – 9.47** | −152.9 – −14.7 |

- **B is not an outlier on any of the three.** It lands at the uninvolved median, so the coupling
  is not buying the defense a favourable threshold.
- **No transcript-level verdict moves.** A accepted, all three attacks rejected, under B's
  thresholds and under each of the five.
- **One segment-level verdict moves**, and not because of the coupling: `interp-*` segment 8 scores
  z = 5.77, flagged under three of the five uninvolved thresholds and missed under two.
- **The suspected mechanism is not the real one.** `glued`'s B-side segments 6–8 score z = 0.18–0.45
  — they are missed at *any* honest threshold, because a spliced tail is a genuinely contiguous
  honest series and a local-outlier statistic has nothing to see. That is finding F1's territory,
  not a calibration artifact. (Phase 1a's comment argues the coupling "raises the threshold to cover
  B's spread"; the numbers say it does not measurably raise it. Its conclusion holds for this other
  reason.)

**What the probe did surface** is bigger than the coupling: `calibrate_thresholds` is
`max|z| × 1.5` over m segments, and at m = 8 that max swings **2.2×** across honest seeds
(4.23 → 9.47). Any detection inside that band is decided by which honest run drew the calibration.
Same subject as the open C1 follow-up in §4.0 on the 1.5× margin, which stays a test-scale decision.
What is deferred is only what the *scaled* runs use: task **G7** fixes the reference run, margin and
window once at reduced tier and carries them into the paper-exact run.

### Findings worth carrying forward

- **F1.** The val-loss trajectory does not detect same-stage glue-ing. Two independent runs reach
  similar validation loss at the same step, so the curve stays smooth. Consistent with the paper,
  which attributes Figure 4 detection to the weight-change spike and memorization. Encoded as a
  negative control, not a failure.
- **F2.** The weight-change spike depends on a convention the paper does not state. Under
  `larger_batches` (declared step count, bigger batches) the attacked segment's displacement is
  unchanged to within 1%, and the check is blind at all three positions. Figure 6's middle panel
  implicitly assumes a Prover that took *extra optimizer steps*.
- **F3.** Small additions (+5%) evade the cheap check except late in training, where the baseline
  displacement is small enough for 5% to stand out.
- **F4.** Segment retraining is the only check with recall 1.0 in Phase 1 — the concrete case for
  Appendix A's expensive step 6.
- **F5.** Attacking one segment perturbs its neighbours' local statistics enough to cause
  occasional false positives. These cost a wasted retrain, not a wrong verdict, since step 6
  resolves whatever the cheap checks flag.
- **F6.** The memorization diagonal needs `steps_per_segment` much larger than Adam's momentum
  horizon 1/(1−β₁) ≈ 10 steps. Measured honest hit rate: 0.667 at 10 steps/segment, 0.333 at 20,
  **1.000 at 60 and at 120**. Below that, segment *i*'s gradients still drive segment *i+1* and
  ΔM(Π_i, W_{i+1}) stays high. The paper's 1,000 steps/segment gives a ratio of 0.01 — deeply
  safe — so this is a small-scale requirement, not a finding about the paper.
- **F7.** `M` is a poor diagonal statistic and `ΔM` is a good one (hit rates 0.125 vs 0.625 on the
  same honest transcript). `M(d, W_j)` keeps growing as the model improves on training-like data,
  so its peak drifts to the end of training. Appendix F plots both; only ΔM's argmax tracks the
  diagonal, which matches §4.2's wording that **ΔM** peaks at `W_i`.
- **F8.** **The interpolation attack needs run B to share run A's initialization.** Two
  independently initialized networks are not linearly mode connected, so interpolating between them
  crosses a loss barrier: the fabricated checkpoints sit **+0.90 to +1.57** above the honest loss
  curve, and the curve visibly *rises* for two segments. With a shared `W₀` the excess is only
  **+0.15 to +0.18** — the "perfectly overlaps" regime Figure 5-left shows. An honest Prover cannot
  build the shared-init variant (the protocol ties both `W₀` and the order to `s`); an attacker can.
- **F9.** A *local* outlier test on the loss curve is blind to a **sustained** shift, so
  `val_loss_continuity` misses even the +1.5 barrier (recall 0.00). A baseline-free
  `val_loss_monotonicity` check — loss should not rise — catches it (recall 0.33 on that variant),
  but never fires on the shared-init variant, so it does not rescue the val-loss family against the
  real attack.
- **F10.** Uniform interpolation contradicts the declared LR schedule, leaving a signature: the
  fabricated displacements are **exactly constant** while the cosine schedule implies they should
  decay, so displacement-per-LR rises monotonically through the tail (77.8k → 602k) and the final
  segment crosses the calibrated threshold. LR normalization therefore gives §4.1's weight-change
  check partial power (1 of 6 segments) against an attack the paper describes as defeating it. A
  dedicated trend test on displacement-per-LR would likely catch the whole tail (task T16).

---

## 5. Caveats

| id | caveat |
|---|---|
| **C1** | **Resolved — the prediction held (T2 + T17 done).** Displacement/val-loss outlier statistics are LR-normalized, which removed a systematic warmup false positive and strengthened the glue signal (z 40 → 320). The residual thin margin — honest max \|z\| **3.89 against a threshold of 4.0** in the addition config — was attributed to m=8 making a ±4 window non-local, and re-running at m=18 confirms it. See §4.0 for the measured table: the margin widens 1.23 → **1.62** and the false positive disappears. Two follow-ups the re-run surfaced are open, also in §4.0. |
| **C2** | **Resolved for phase 2 (task T1 done).** `z_threshold = 4.0` was a guess; thresholds are now calibrated from a **held-out** honest run via `checks.calibrate_thresholds`, exactly as ε is calibrated from honest re-executions. Calibrating on the transcript under test would zero its false positives by construction, so the held-out run matters. Measured: `val_loss_continuity` needs **25.6**, so 4.0 was far too tight and was the source of the phase-1/2 false positives; `weight_displacement` needs 4.60, so the guess was about right there. **Phases 1a/1b now calibrate the same way (T17 done):** phase 1a calibrates on run B, which it already builds as splice material; phase 1b trains a held-out run B for the purpose. `--no-holdout-calibration` restores the fixed z=4.0 for before/after comparisons. |
| **C3** | ε is degenerate under strict determinism (honest error exactly 0 ⇒ ε = floor). It only becomes a real calibrated threshold in realistic mode on GPU. All Phase-1 ε results are therefore qualitative. |
| **C4** | `retrain_forward=False` (the paper's single-segment attack) leaves the attacked transcript inconsistent after the attacked segment. Those segments are labelled `excluded` and scored neither way. `retrain_forward=True` builds a consistent tail at higher cost. |
| **C5** | The retraining check is run on a chosen few segments, so its recall is over *examined* segments. `tampered_coverage` is always reported alongside (0.50 in phase 1a). |
| **C6** | Test-tier pools are offline stand-ins: `same_dist` = Shakespeare `val.bin`, `other_dist` = this repo's Python source. Reduced/paper tiers point at a held-out OWT slice and the Pile's GitHub component — config-only change. |
| **C7** | Three `larger_batches` arms are arithmetically inexpressible at test scale and are **reported as skipped**, never silently dropped. All four combinations are feasible at paper granularity (asserted by test). |
| **C8** | `m = 8` throughout the test tier vs the paper's 18. Every local statistic is noisier than it will be at scale. |
| **C10** | The phase-2 `memorization_diagonal` check flags a segment when its ΔM margin is negative, i.e. the peak is in the wrong place. That criterion is principled (not a tuned z-score) and needs no calibration, but it is binary per segment; a margin *magnitude* threshold is available and untuned. |
| **C11** | Memorization misses the final interpolated checkpoint of the shared-init variant, because that checkpoint literally *is* run B's real final weights — its memorization is genuine, just for the wrong dataset. Detecting it needs the data-order test (phase 4) or retraining. |
| **C12** | **Phase 2's held-out run is not fully held out.** Run B is the threshold reference *and* the glue source *and* the interpolation target, so its checkpoints are inside the transcripts being judged — phase 1a shares this, phase 1b trains its own. **Measured (§4.1): no effect.** B's thresholds land at the median of five uninvolved honest runs, no transcript-level verdict moves, and the one segment-level verdict that moves is calibration-run noise. Kept as is at test tier; the arrangement is decided at reduced tier, **task G7**. |
| **C9** | Memorization is absent from Phase 1b by design; the paper's claim that it *cannot* detect data addition is a §4.2 matter and gets tested in Phase 2. The premise (added data is unaddressable within `D`) is asserted now. |

## 5b. Deviations from the paper's method — the review list

Every place this code does something the paper does not describe. A reproduction's numbers only
mean something against the paper if this list is short, deliberate, and known. **Nothing is added
here without asking the user first** (see the rule in START HERE).

| id | deviation | status |
|---|---|---|
| **D1** | **LR normalization** of the displacement and val-loss outlier statistics — both are divided by the segment's mean learning rate before scoring. §4.1 describes neither. | **approved 2026-08-18, primary.** The raw statistic stays in every CSV (`displacement`) and is one flag away (`spec=None`) |
| **D2** | **`val_loss_monotonicity`**, an extra check with no counterpart in the paper: flags a segment whose validation loss *rises* by more than a held-out honest run ever does. | **approved 2026-08-18, primary** (same decision as D1) |
| **D3** | **Held-out threshold calibration** for the outlier checks (`calibrate_thresholds`, margin 1.5×). The paper gives no numeric threshold for §4.1's outlier tests at all, so some rule was unavoidable; this mirrors the ε methodology the paper *does* state. | forced by a gap, but the specific rule (1.5×, held-out run) is ours — and it is **provisional**: the source run and the margin are fixed once at reduced tier and carried to the paper run, **task G7**. Its weak point is that `max\|z\| × 1.5` swings 2.2× across honest seeds at m=8 (§4.1) |
| **D4** | **`window = 4`** — the outlier statistic is local, scored against the ±4 nearest segments. The paper says only "relative to nearby segments". | forced by a gap; the value is ours |
| **D5** | **`memorization_diagonal` scores a margin**, `ΔM(Π_i,W_i) − max_{j≠i} ΔM(Π_i,W_j)`, rather than the paper's bare red/magenta hit-or-miss. Threshold 0.0 makes it exactly equivalent to hit/miss; a magnitude threshold exists and is unused. | equivalent at the default; see caveat C10 |
| **D6** | **`NOISE_RTOL`** floor on the MAD scale — a float32 quantization guard, not a statistical threshold. | numerical hygiene, not a method change |
| **D7** | **Confusion tables / FPR / union verdicts** (`potd/evaluation.py`). The paper reports detection qualitatively. | measurement of our own runs, not a change to any defense |
| **D8** | **`decay` figure** plots ΔM against *offset from each segment's own diagonal*, collapsing every segment onto a shared origin. The paper's Fig 4-right plots memorization against *absolute checkpoint*. | presentation only; the paper's version is now rendered as `memorization_over_time`, and `decay` is kept as an extra view |

D3–D7 are either forced by something the paper leaves unspecified or are measurement rather than
method. D1 and D2 are genuine additions to the paper's defenses; they were built before this rule
existed, put to the user on 2026-08-18, and **approved as the primary statistics**.

**The standing consequence, which every report must keep visible:** because the weight-change and
val-loss checks score an LR-normalized statistic, their recall and false-positive rates are **not
directly comparable to Figures 4 and 6**, whose checks score the raw quantity. The raw columns are
recorded on every run (`displacement`, `val_loss_increment`) so the comparable numbers can be
produced at any time without retraining. Finding F10 exists only because of D1 and would not
survive its removal.

## 6. Open paper ambiguities (flagged, both branches implemented where relevant)

1. `n_v` — unspecified. Default `k`.
2. Appendix F's "100% data" for GPT-2 memorization plots would cost more than training at paper
   scale; α stays a knob (default 0.01, the value used for the attack figures).
3. Data-subtraction step-count convention — unspecified. Phase 3 will report both
   (`resample_retained` vs `fewer_steps`).
4. Data-addition batching convention — unspecified. **Both implemented and reported; they give
   materially different detectability** (finding F2).
5. Glue `j` ("j ≫ 0") is `glue_after + 1`, which is forced if the spliced transcript is to keep m
   segments. Configurable.

## 7. Tasks for later

**Figures — do these first**

- [x] T18. **Done.** `potd/figures.py` + the `potd figures` CLI + 19 unit tests. Five renderers,
      one per quantity the paper plots, over the result CSVs: `displacement` (Fig 4-left,
      Fig 6-middle), `val_loss` (Fig 5-left), `memorization_matrix` with the red/magenta argmax
      boxes (Fig 4-middle, Fig 5-right, App F.1), `retraining` with per-replicate whiskers and the
      ε line (Fig 6-right), and `decay` (the forgetting curve). Adds `report.read_rows`, the
      inverse of `write_rows`, and `matplotlib` to `requirements.txt`.
- [x] T19. **Done.** Phase 1a figures — the glue spike at the splice is Fig 4-left.
- [x] T20. **Done.** Phase 1b figures — displacement and retraining, one figure per addition mode
      so the dozen arms stay readable.
- [x] T21. **Done.** Phase 2 figures — 8 memorization heatmaps (4 transcripts × `M`/`ΔM`), plus
      val-loss, displacement and the forgetting curve.
- [x] T23. **Done — axis convention checked against the article.** The paper indexes these plots by
      **checkpoint**, never by segment: Figure 6's caption uses both words for one position
      (*"Plotting weight-changes between checkpoints, a Verifier can see a suspicious spike at the
      attacked segments"*), which is consistent because `R(W_{i−1}, Π_i) → W_i` makes segment `i`
      exactly the interval ending at checkpoint `i`. Same values, same positions — a labelling
      difference only. `displacement` now says `checkpoint i (change from W_{i-1} to W_i)`.
      The check also found a **figure type we were missing**, now added: `memorization_over_time`,
      the same grid as the heatmap read as lines over absolute checkpoints — Fig 4-right
      (*"average ℳ for each data segment across time"*) and Fig 6-left. Renders from the existing
      `memorization_matrix.csv`; no new measurement. 34 figures now, up from 26.
- [ ] T22. **Re-render every figure once the C1 follow-ups land.** The 26 figures currently on disk
      were rendered from the **pre-C1 m=8 fixed-threshold CSVs** and their numbers are superseded —
      each says so in its own subtitle (`m=8 · thresholds: fixed z=4`). Re-rendering after the
      phase experiments are re-run costs seconds; that is why the CLI is decoupled from training.

**Before the reduced/paper runs**
- [x] T1. **Done.** Calibrate `z_threshold` from a held-out honest transcript (caveat C2).
- [ ] T2. Re-run Phase 1a/1b at m=18 to check whether the C1 margin widens as predicted.
- [ ] T3. Prepare the reduced-tier OWT slice + the two real reserve pools
      (`data/openwebtext_slice/`, `data/openwebtext_reserve/`, `data/pile_github/`).
- [ ] T4. Validate DDP data-consumption invariance on a real multi-GPU node (unit-tested only).
- [ ] T5. Re-measure ε in `realistic` mode, where it is not degenerate (caveat C3).
- [ ] T25. Fix the calibration parameters (reference run, margin, window) in one reduced-tier pass
      and carry them into the paper-exact run instead of re-deriving them there — **task G7** in
      `docs/FULL-SCALE.md`. Closes caveat C12. Needs a small piece of plumbing first: a way to
      *supply* a per-check threshold dict, which `checks.resolve_threshold` already accepts but no
      CLI flag reaches.

**Phases remaining**
- [x] T6. **Done.** `potd/metrics/memorization.py` — `M`, `ΔM`, the matrix, the argmax diagonal
      test, the forgetting curve. Still to add: App-F's fraction-above-50th-pct,
      fraction-below-10th-pct and ΔM histograms (these arrive with phase 3, which needs the
      same quantile machinery).
- [x] T7. **Done.** Phase 2a interpolation attack, both init variants.
- [x] T8. **Done.** Phase 2b glue-ing re-tested under memorization; the diagonal cuts off at the splice.
- [ ] T9. Phase 3/2 follow-up: confirm memorization cannot detect data addition (caveat C9) by
      running the phase-2 memorization check against the phase-1b attacked transcripts.
- [ ] **T10. Phase 3 — NEXT.** PBQ/FBQ/λ vs data subtraction. Concretely:
      1. `potd/metrics/memorization.py` — add `pbq()`, `fbq()`, `lambda_bound()` on top of the
         existing `LossGrid` (it already holds per-datapoint ΔM for an α-sample of every segment and
         of `D_v`, which is exactly the required input). Add App-F's fraction-above-50th-pct and
         fraction-below-10th-pct as the same `FBQ` at `p=0.5` / `p=0.1`, plus ΔM histograms.
      2. `potd/checks.py` — a `subtraction_bound` check flagging λ above an honest-calibrated
         threshold, following the held-out calibration pattern already used for the z thresholds.
      3. `potd/attacks/data_subtraction.py` — κ ∈ {0, 5, 50, 95}% on a chosen segment, with
         `subtraction_mode` ∈ {`resample_retained`, `fewer_steps`} (ambiguity #3) — report both.
      4. `potd/experiments/subtraction.py` + `configs/experiments/subtraction-test.yaml`
         (needs ≥60 steps/segment per finding F6, and k large enough that 5% of a segment is a whole
         number of datapoints — mirror `addition-test.yaml`'s divisibility reasoning).
      5. Claim tests: λ≈0 at κ=0; λ rises with κ; bimodal ΔM at κ=50%; FP/FN accounting as usual.
      6. Also close T9 here: run the memorization check against the phase-1b attacked transcripts to
         confirm it cannot detect data addition (caveat C9).
      Parameters from the paper: p ∈ {0.1, 0.2}, α = 0.01, **20 random seeds**.
- [ ] T11. Phase 4: App-B binomial data-order test; reorder and init-spoofing attacks.
- [ ] T12. Phase 5: `potd/verify.py` implementing App-A steps 1–7 + A.1 cost accounting.
- [ ] T13. Paper-exact end-to-end run (see cost estimate below).

- [ ] T16. Add a trend test on displacement-per-LR: uniform interpolation makes it rise
      monotonically (finding F10), which is far more diagnostic than the single flagged segment.
- [ ] T17. Re-run phases 1a/1b with held-out threshold calibration so all phases report
      comparable false-positive rates.

**Engineering**
- [x] T24. **Done — blocker for every GPU run, found in review.** `param_order()` read parameter
      names off the *wrapped* module while `state_dict()`/`flat_param_vector()` read them off
      `_core()`, so the manifest and the checkpoints disagreed whenever the model was wrapped.
      Both `paper.yaml` and `reduced.yaml` set `compile: true`, and the paper tier is 4×A40 DDP,
      so this hit exactly the runs not yet spent: `compile` alone and DDP alone made
      `transcript.weights_vector` raise `KeyError`; DDP+compile wrote `module._orig_mod.*` keys
      that no fresh adapter could load, taking out `checks.val_loss_trajectory` and
      `memorization.evaluate` outright. `_core()` now unwraps both wrappers and `param_order`,
      `num_params`, `estimate_mfu` and `config` all go through it (`estimate_mfu` is called
      inside the training loop, after wrapping, so it raised `AttributeError` mid-run on DDP).
      The test tier sets `compile: false`, which is why the suite was green throughout — and the
      two pre-existing prefix tests pinned a combination adapters never write (prefixed state
      dict against unprefixed `param_order`). 24 regression tests now cover all four wrapper
      shapes (`plain`, `compile`, `ddp`, `ddp_of_compile`) at both the adapter and the transcript
      layer; 11 of them fail on the pre-fix code, and the `plain` control passes throughout, as
      it should. DDP is stood in for by `_FakeDDP`, which reproduces the only two things that
      matter here — the `module.` prefix and DDP's refusal to forward attribute access — without
      a process group.
- [ ] T14. `ConcatDatapointIndex.batch` gathers mixed batches row by row; fine at current scale,
      worth vectorizing before paper-scale attack runs.
- [ ] T15. Transcript size: 19 checkpoints × ~1.5 GB (model+Adam) ≈ 28 GB/run at GPT-2 124M.
      `potd prune` exists; wire it into the experiment runners.

## 8. Cost estimate for the scaled runs (not yet spent)

| | tokens | 1×A100 @35% MFU | 1×H100 | transcript |
|---|---|---|---|---|
| reduced, runs A+B | 0.55 B | 2.4 h (~$4) | 0.8 h | 28 GB/run |
| paper-exact, runs A+B | 8.85 B | 38.6 h (~$50–75) | 12.2 h (~$30–50) | 28 GB/run |

Data-addition retrains add ~24 single-segment runs (3 segments × 2 types × 4 seeds), ≈ 1/18 of a
run each. Paper-exact is far cheaper than the paper's "4×A40, days" implies, since one A100 is
roughly 5× an A40 here — worth reconsidering whether the reduced tier is needed at all.

## 8b. Artifacts on disk (not in git — regenerate if missing)

| Path | What it is |
|---|---|
| `transcripts/test/phase1a/{A,B-*,glued}` | phase 1a runs and the glued attack transcript |
| `transcripts/test/phase1b/{A,seg*-*}` | phase 1b honest baseline + 9 data-addition arms |
| `transcripts/test/phase2/{A,B-independent,B-shared-init,interp-*,glued}` | phase 2 runs and attacks |
| `results/test/phase1a-glue/` | displacement, val_loss, checks, retraining, confusion, union_detection |
| `results/test/phase1b-addition/` | + configs.csv (per-arm parameters) |
| `results/test/phase2-memorization/` | + memorization_matrix.csv, diagonal.csv, decay.csv |
| `results/<tier>/<phase>/figures/` | paper-style PNGs, regenerated by `potd figures` in seconds |

`transcripts/` and `results/` are gitignored. Every one is reproducible from the commands in §9;
the phase experiments accept `--reuse` to skip retraining existing honest runs.

## 9. Reproducing what exists

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/shakespeare/prepare.py
.venv/bin/python data/pools/prepare.py
.venv/bin/python -m pytest tests -q                       # the suite; counts and timings in §1

P=.venv/bin/python
$P -m potd.cli experiment glue         --config configs/experiments/glue-test.yaml         --replicates 4
$P -m potd.cli experiment addition     --config configs/experiments/addition-test.yaml     --replicates 4 \
      --modes extra_steps,larger_batches
$P -m potd.cli experiment memorization --config configs/experiments/memorization-test.yaml --replicates 2

$P -m potd.cli figures --tier test          # paper-style figures over every phase's CSVs
```

Every experiment writes `results/<tier>/<phase>-<name>/*.csv` plus `summary.json`, including
`confusion.csv`, `confusion_aggregate.csv` and `union_detection.csv`. Add `--reuse` to keep existing
honest transcripts instead of retraining them. Phase 2 takes ~3 min from cold on a laptop CPU.

## 10. Document map

| File | Role |
|---|---|
| `docs/PROGRESS.md` | **this file** — live status, results, caveats, tasks. Outranks the plan. |
| `docs/PLAN.md` | the approved plan: phases, gates, tiers, decisions. Intent, not status. |
| `docs/paper/00-index.md` | paper notes index + which files each phase needs |
| `docs/paper/01`…`09` | the paper split by topic, so a phase loads only what it needs |
| `README.md` | orientation for someone new to the repo: setup, tiers, usage |
