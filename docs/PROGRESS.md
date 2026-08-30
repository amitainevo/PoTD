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
> **Next up: the reduced / paper-tier GPU runs.** Every phase (0–5) is now done and validated at
> **test tier**; what remains is the scaled runs (T13 and the full-scale G-tasks in
> `docs/FULL-SCALE.md`) plus a few deferred cleanups — and **no GPU has been spent yet**. **Phase 4b
> (§4.3 init-spoofing vs the App-A step-3 init check) is done** and at its ⛔ approval gate — see §4.
> Phases 0–3 and 4a are done; **Phase 5 (the App-A verify orchestrator, T12) is done at test tier** —
> see §4 (accept + glue-reject end to end, C19–C21 green, cost measured). The 5 red phase-1b claim
> tests are **intentional** (the C1 follow-ups in §4.0, approved for test tier and deferred to G7);
> nothing else fails.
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

Last updated: 2026-08-30 — **Phase 5 step 4a shares one D_v grid, and `run_4b` is gone (4b always
runs).** Step 4a was already ±β-windowed (Appendix A step 4a, β=2), but it re-evaluated the *same* D_v
sample inside every segment's window (~18×) — D_v was exactly half of 4a's cost. Appendix A says D_v is
"the same sample at every checkpoint," so each segment now evaluates only its own `Π_i` over the window
and **splices D_v from the single all-checkpoints reference grid** (`mem.combine_with_val`,
`evaluate(include_val=False)`); the splice is bit-identical (same tag/α/seed), so the diagonal test, λ
and 4b are unchanged. Separately, the `run_4b` flag (a leftover from before 4b was implemented) is
**removed** — Phase 5 always runs step 4b; the obsolete full-grid `data_order_results` sentinel path is
deleted. **Cost: 4a ≈ 318.5 % → 159.3 %; total 400 %/450 % → 241 %/291 %** at α=1.0 (4a 159.3, 4b 35.2,
4d 35.2, step 6 11.1/61.1). Verdicts unchanged (all 9 verify claims green — honest **accept**, glued
**reject**, every attack caught by its attributed step; C19–C21 now also run 4b). Statistic-preserving +
more faithful to Appendix A — **no new §5b deviation**; finding **F15** extended. 319 unit+smoke (was
318: +2 `combine_with_val`, −1 removed 4b-sentinel test). Across both sessions the Verifier is
**≈ 1033 %/1083 % → 241 %/291 %** at α=1.0. — Earlier (2026-08-27): **Phase 5 step 4b now matches the
paper's A.1 cost relation: `z_i` is estimated by sampling.** The verification's data-order test was importing the phase-4a *experiment's*
full grid (every training point at every checkpoint, α·n·(m+1) — 4b ≈ 669 %, ~(m+1)/2 ≈ 9.5× over
budget). But App-B defines `z = median_{d∈D} ΔM(d,W_i)` *"(estimated by sampling)"* and A.1 budgets it
as the small **"random training points: α·k"** row inside `4α·n·s/3` (`06-combined-protocol.md:54-72`).
So `verify` now builds a small random-training reference **D_t** (α·k points, one segment's worth, at
every checkpoint — `mem.evaluate(train_ref=…)`, owner `TRAIN_REF_OWNER`), takes `z_i` = its median, and
lifts the count `t_i` from step 4a's windowed `Π_i` (no new passes); D_v is evaluated **once** (in the
reference grid, charged to 4d). `checks.sampled_data_order_check` / `data_order.sampled_order_statistic_rows`.
**Cost: 4b ≈ 669 % → ≈ 35 %; total ≈ 1033 %/1083 % → 400 %/450 %** at α=1.0 (4a 318.5, 4b 35.2, 4d 35.2,
step 6 11.1/61.1) — every step-4 inference term is now O(α·n), matching A.1 (at α=0.01 the step-4 term is
≈ 3.9 %, ~A.1's 1.3 %; the residual is the ±β window on 4a, a separate β knob). Verdicts unchanged (honest
**accept** 0 FP, glued **reject**, `data_order` still flags only spliced segments — C22/C23 green). A
**faithfulness alignment** (we were over-computing an exact median the paper never asks for), re-measured —
**no new §5b deviation**; the *phase-4a experiment* keeps its full grid (it sweeps candidate orders — the
sampled form is verification-only). Finding **F15**. 318 unit+smoke (was 314) + verify claims green.
— Earlier: **Phase 5 step 4b wired live: the Appendix-B data-order test is no longer
a skeleton in the combined protocol.** `verify.data_order_results` computes the Verifier's own
α-sample-of-D LossGrid, regroups it by the *claimed* order (never provenance), and delegates to the
phase-4a `checks.data_order_check`; the phase-5 demo enables it (`run_4b`) and the ledger charges its
own forward passes to step 4b. Honest **accepted**, data-order 0 FP; glued **rejected** with
`data_order` independently flagging 7/9 spliced segments (F13 slip on 2). Cost was
**≈ 1033 % / 1083 %** at α=1.0 (4b's full grid ≈ 669 %; now superseded by the sampled form above).
9 verify claim tests (new **C23**), all green. This was
the last open test-tier piece; the reduced/paper GPU runs remain deferred (`docs/FULL-SCALE.md`).
— Earlier: **Phase 4b done: the §4.3 fixed-initialization pin vs the init-spoofing
attack** (T11, 4b). The Verifier recomputes `W_0 = G_r(s)` and rejects any claimed init that differs
(Appendix A step 3, `checks.init_check`; App-D hardness cited); the attack keeps the honest tail and
only fakes checkpoint 0. Honest **accepted** (0 FP); a δ-sweep is caught exactly when max|Δ| exceeds
the float-dust tolerance `INIT_ATOL=1e-6` (crossover δ=1e-6), sub-tolerance perturbations the expected
false negatives; a foreign run's init (dev 0.144) **rejected** wholesale. Exact comparison → no
calibration, no re-execution (ε n/a). New finding F14; **no new §5b deviation**; 18 unit + 7 claim
tests; constants moved to `constants.py` and the `cli` / `verify` step-3 hooks wired. Also **Phase 5
done at test tier** in the parallel lane (App-A steps 1–7 + A.1 cost ledger; honest accept / glue
reject, C19–C21 green, caveat C13). ⛔ Now at the 4b gate — **phases 0–5 all done at test tier**;
only the reduced/paper GPU runs remain. — Earlier: **Phase 4a done: the §4.3 / Appendix-B data-order
test vs the reorder / substitution attack** (T11, 4a only). The reorder attack keeps the honest weights and only claims a
fabricated data order (no retraining); the App-B binomial test, run on one honest LossGrid regrouped
by each candidate order, separates them decisively: the true order pools to t/n_t = 0.93 (p ≈ 0)
while `random_perm` / `cyclic_shift` / `byte_edit` all sit on the Binom(n_t, ½) null (pooled p
0.47–0.95). `data_order` recall 0.981, **0 false positives**; all three attacks **rejected**, honest
**accepted**. The §4.1 weight/loss checks are blind to reorder (recall 0, finding F13) — the App-B
test is the sole detector. One byte suffices (`byte_edit` ≈ a global shuffle: §4.3 avalanche). New
finding F13, deviation D10 (α=0.05 flag level, approved 2026-08-25), 8 claim tests + 33 unit.
— Earlier: **Phase 3 done: the §4.2 λ upper bound
vs data subtraction** (T10 + T9).
24-arm sweep at m=18: honest and every κ=0 control accepted, all 18 κ>0 arms rejected (0 FN, 0 FP);
λ near 0 at κ=0 and rising to ~1 (Fig 7); κ=50% ΔM bimodal (F.4); memorization confirmed blind to
addition (C9). New finding F11 (the two step conventions differ), new deviation D9 (held-out λ
threshold, approved), 10 claim tests + 15 unit tests, 28 figures. — Earlier the same day: **C8 resolved: phase 2 (memorization) raised m=8 → m=18** for
cross-phase comparability, matching phases 1a/1b and the paper. This surfaced a **segment-1 warmup
artifact** (the 11.1% Appendix-E warmup spans `0.111·m` segments — <1 at m=8, but 2 at m=18 — so
segment 1 trains entirely at the coldest LR and its ΔM peak slips to W₂, dropping the honest
diagonal to 0.944). Fixed by pinning the memorization config's warmup to **1 segment** (finding
F12); honest diagonal back to **1.000**, all attacks rejected, phase-2 claim suite green. Also
found: at m=18 **glue-ing is caught completely** (Fig 4-faithful; m=8 missed one segment). C1
follow-ups remain deferred to G7.

---

## 1. Phase status

| Phase | Defense | Attack | Status |
|---|---|---|---|
| 0 | infrastructure | — | **done** |
| 1a | §4.1 PoL tools | glue-ing | **done** |
| 1b | §4.1 PoL tools | data addition | **done** |
| 2a | §4.2 memorization | interpolation | **done** |
| 2b | §4.2 memorization | glue-ing (re-test) | **done** |
| 3 | §4.2 λ subtraction bound | data subtraction | **done** |
| 4a | §4.3 hash-seed + data order | reorder / substitute | **done** |
| 4b | §4.3 fixed init | init spoofing | **done** |
| 5 | Appendix A combined protocol | all | **done** (test tier) |
| — | reduced-tier and paper-tier runs | all | **not started** (no GPU spent yet) |

Test suite: **319 unit+smoke** (303 core — 252 + Phase-4a's 33 + Phase-4b's 18 — plus the
Phase-5-analysis detection-power's 11 and step-4 cost work's 5: `test_data_order.py` +3
sampled-reference, `test_datapoints.py` +1 `count`, `test_memorization.py` +2 `combine_with_val`,
−1 removed 4b-skip-sentinel) in ~11 s plus the claim tests, laptop CPU.
`.venv/bin/python -m pytest tests -q`. **Phase 2 now runs at m=18** (warmup = 1 segment), so its
**20 memorization claim tests take ~11 min** and the claim suite is correspondingly slower than the
old m=8 timing. **Phase 3 adds 10 claim tests** (~9 min: it trains runs A+B at m=18 and computes two
full loss grids). **Phase 4a adds 8 claim tests** (~3.5 min: it trains runs A+B at m=18 and computes
one loss grid — no retraining, since the reorder attack keeps the honest weights). **Phase 4b adds 7
claim tests** (~4 s: base m=4 — the init check reads only checkpoint 0, so there is no F6
long-segment constraint and no retraining). **Phase 5 adds 9
verify claim tests** (~13 min: it trains A+B, builds the glue attack plus one transcript per other
attack, and runs the full seven-step Verifier on each — C17/C18 accept+glue-reject, C19–C21 the other
attacks, C22 the cost ledger, C23 the now-live step-4b data-order test; **0 skipped**, all green). **5 phase-1b claim tests are intentionally
red** (see §4.0: C1 follow-ups deferred to G7); **phases 2, 3, 4a, 4b and 5 are fully green**; nothing
else fails.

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
Test tiers scale warmup as the same *fraction* of total steps (11.1%; nearest integer at small m)
— **except the memorization config, which pins warmup to one segment.** The 11.1% rule makes warmup
span `0.111·m` segments: <1 at m=8 (why phase 2 worked there) but 2 at m=18, and a 2-segment warmup
over 60-step segments leaves segment 1 at the coldest LR and starves its memorization diagonal
(finding F12). The paper's 1000-step segments are immune, so this is a test-scale training-config
choice, not a change to the detection method (and not a §5b deviation). **The LR schedule was never
modified.** What is LR-normalized is the Verifier's detection statistic, using a schedule already
declared in `M`.

---

## 4. Results so far (test tier, `results/test/`)

> **The phase 1a/1b tables in §4.1 and §4.2 below are from the superseded m=8 fixed-threshold
> runs.** Both configs are now m=18 with held-out calibration; the tables are re-measured when
> phase 1b's two open decisions in §4.0 are settled. **Phase 2's table below is the current
> m=18 + warmup-1-segment run** (2026-08-23).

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

**Two follow-ups the re-run surfaced — approved for test tier, deferred to G7 for refinement:**

1. **`val_loss_continuity` false-positives on segments 17 and 18** of the honest phase-1b run (5 FPs
   across the arms). *Not* evaluation noise — that was tested and rejected: the increments are
   paired on the same `D_v`, so their SEM is ~0.001 and even segment 17's −0.0045 is 4.1σ. The
   cause is that near the LR floor the per-segment improvement becomes *relatively* volatile
   (−0.0045 vs −0.0160, a 3.5× swing) while the local MAD shrinks with it. Both offending segments
   sit at the series boundary, where the ±4 window is one-sided — as does phase 1a's warmup FP at
   segment 1, and as does every segment at m=8, which was C1's own diagnosis. **Approved:** keep
   the current ±4 boundary handling for test tier. At reduced/paper tier (G7), revisit whether a
   one-sided window at series edges needs special handling.
2. **Displacement recall fell 0.44 → 0.22.** The +50% same-dist attack on the middle segment scores
   z=3.36 against the calibrated 5.81 and hides. `segment_retraining` still catches it (recall 1.0)
   and the union verdict still rejects every arm, so this costs retraining-budget efficiency, not a
   missed attack. **Approved:** keep the 1.5× calibration margin for test tier. At reduced/paper
   tier (G7), revisit whether the margin is stable across corpus and scale.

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

### Phase 2 — memorization vs interpolation and glue-ing (m=18, 60 steps/segment, warmup = 1 segment)

Raised from m=8 to m=18 for cross-phase comparability (C8). The 11.1% Appendix-E warmup spans 2
segments at m=18 and starved segment 1's diagonal (honest hit rate 0.944, a uniform segment-1 false
positive); pinning warmup to **1 segment** restores a perfect diagonal (finding F12). Thresholds
calibrated **out of sample** on a held-out honest run B (`val_loss_continuity` → 19.32,
`weight_displacement` → 8.87, monotonicity tolerance → −7.21). ε = 1e-6.

| check | recall | FPR | coverage |
|---|---|---|---|
| `segment_retraining` | 1.00 (6/6 examined) | 0.00 | 0.171 |
| `memorization_diagonal` | **0.943** (33/35) | **0.00** | 1.00 |
| `val_loss_monotonicity` | 0.171 (6/35) | 0.00 | 1.00 |
| `weight_displacement` | 0.029 (1/35) | 0.00 | 1.00 |
| `val_loss_continuity` | 0.00 (0/35) | 0.00 | 1.00 |

ΔM diagonal hit rate: honest **1.000**, interp-independent 0.278, interp-shared_init 0.333,
glued 0.556. Union: all three attacks **rejected**, **zero false positives anywhere**. Glue-ing is
now **caught completely** (9/9 spliced segments — Fig 4's "diagonal cuts off cleanly"; the m=8 run
missed one). Interpolation: independent-init fully caught (13/13); shared-init 12/13 — segment 13's
interpolated checkpoint coincides with an on-diagonal peak and slips the cheap checks, but the arm
is still rejected. Both the glue inversion and the lone interp slip are finding **F12**.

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

### Phase 3 — data subtraction and the λ upper bound (m=18, 60 steps/segment, warmup = 1 segment)

The Prover claims a segment of `k=240` datapoints but secretly trains on only `(1−κ)` of them. Swept
κ ∈ {0, 5, 50, 95}% at the paper's three positions (1, 10, 18) under both step conventions
(ambiguity #3). λ = FBQ(Π_i, p, W_i) / FBQ(D_v, p, W_i) is calibrated held-out on run B
(`subtraction_bound` → 0.44) with a λ-scaled floor (`LAMBDA_FLOOR=0.1`, deviation D9). ε = 1e-6.

| check | recall (κ>0) | FPR | coverage | note |
|---|---|---|---|---|
| `segment_retraining` | **1.00** (24/24) | 0.00 | 1.00 | the backstop — catches every κ, incl. +5% |
| `subtraction_bound` (λ) | 0.67 (16/24) | 0.00 | 1.00 | the cheap inference-only detector; misses +5% |

Union: honest **accepted**; all 6 κ=0 controls **accepted**; **all 18 κ>0 arms rejected — 0 false
negatives, 0 false positives.** λ vs κ at the middle segment (p=0.1), `FBQ(D_v,p)=p` throughout:

| κ | 0% | 5% | 50% | 95% |
|---|---|---|---|---|
| `resample_retained` | 0.000 | 0.000 | 0.625 | **1.000** |
| `fewer_steps` | 0.000 | 0.000 | 0.875 | 0.833 |

- **λ is a tight bound at κ=0 and no bound above it** (Figure 7): near 0 honestly, rising toward 1.
  The +5% arm hides in honest noise (λ ≈ 0–0.13, finding F3's territory) so `subtraction_bound` misses
  it, but `segment_retraining` catches it and the union still rejects.
- **κ=50% ΔM is bimodal** (App F.4): the retained points memorize (ΔM ≈ 0.2) while the dropped points
  collapse onto the D_v distribution (ΔM ≈ 0). λ measures the dropped mass.
- **The two step conventions are not interchangeable** — finding **F11**. `resample_retained` (fixed
  step count) gives a clean monotone sweep; `fewer_steps` turns λ over at κ=95% because 3 steps is
  below the momentum horizon (F6).
- **T9 / caveat C9 confirmed:** an *addition*-attacked segment still peaks on the memorization
  diagonal (hit, margin 0.091 ≥ honest 0.076), so memorization is blind to addition — which is why
  phase 1b catches addition with the §4.1 tools instead. Tested on the 60-step config, not the
  20-step phase-1b transcripts (whose diagonal is broken by F6).

Figures: `lambda_vs_kappa` (Fig 7, one per attacked segment — λ vs κ, dashed λ=κ tight-bound line),
`frac_above_p50` (F.2), `frac_below_p10` (F.3), `delta_m_histogram` (F.4) ×19, plus the F.1
honest-diagonal reference — 28 in `results/test/phase3-subtraction/figures/`.

### Phase 4a — reorder / substitution and the App-B data-order test (m=18, 60 steps/segment, warmup = 1 segment)

§4.3 pins the data order to `s = H(H(d₁)…H(d_a)·s_rand)`. The reorder attack keeps the honest weights
(every checkpoint copied verbatim) and only claims a *different* order — a pure re-labelling, **no
retraining**. Appendix B scores, for each claimed segment `i` at its closing checkpoint `W_i`,

    z_i = median_{d∈D} ΔM(d, W_i);   t_i = #{ d ∈ Π?_i : ΔM(d, W_i) > z_i },   t_i ~ Binom(n_t, ½) under H₀

on **one** honest `LossGrid` regrouped by each candidate order — ΔM is ordering-independent, so no
retraining and no per-order grid. A one-sided `scipy.stats.binomtest` (α = 0.05) turns each segment's
p-value into the union flag; the reference is the **median over D** (paper-explicit), *not* the D_v
quantile phase 3 uses. n_t = k = 240 (α = 1). Cheap §4.1 checks calibrated held-out on run B
(`val_loss_continuity` → 19.32, `weight_displacement` → 8.87). Three fabricated orders: `random_perm`
(global shuffle), `cyclic_shift` (segments rotated by 1), `byte_edit` (flip one byte of one datapoint
→ recompute `s'` → claim `G_p(s')`; the §4.3 uniqueness / avalanche case).

| ordering | pooled t/n_t | pooled p | per-segment t/n_t | verdict |
|---|---|---|---|---|
| **A (true order)** | **0.930** | **≈0 (underflow)** | 0.85–0.98 (each p ≤ 1e-30) | **accepted** |
| `random_perm` | 0.501 | 0.469 | 0.43–0.55 | rejected (18/18) |
| `cyclic_shift` | 0.492 | 0.853 | 0.42–0.57 | rejected (17/18) |
| `byte_edit` | 0.487 | 0.951 | 0.43–0.55 | rejected (18/18) |

Per-check accounting over the three attacks (54 tampered segments) + honest A (18 honest segments):

| check | recall (κ>0) | FPR | precision | coverage |
|---|---|---|---|---|
| `data_order` | **0.981** (53/54) | **0.00** | 1.00 | 1.00 |
| `weight_displacement` | 0.00 (0/54) | 0.00 | — | 1.00 |
| `val_loss_continuity` | 0.00 (0/54) | 0.00 | — | 1.00 |
| `val_loss_monotonicity` | 0.00 (0/54) | 0.00 | — | 1.00 |

Union: honest A **accepted** (0 FP), all three reorder attacks **rejected — 0 false positives
anywhere**. ε is n/a (no re-execution in 4a; the data-order test is inference-only).

- **A decisive separator.** The true order pools to t/n_t = 0.93 (pooled p underflows to 0; each
  segment's own points memorized at `W_i`, per-segment p ≤ 1e-30), while all three fabricated orders
  pool to ≈ 0.49–0.50 with pooled p 0.47–0.95 — squarely on the Binom(n_t, ½) null.
- **One byte suffices (Section-4.3 uniqueness).** `byte_edit` — a single flipped byte of one
  datapoint — yields an order as unrelated to the weights as a global shuffle (pooled p 0.951,
  t/n_t 0.487), because `s` avalanches (≤ 10/4096 shared positions, `tests/unit/test_seeds.py`). The
  concrete demonstration of the uniqueness argument the App-B test exists to enforce.
- **Reorder is invisible to §4.1 (finding F13).** The attack keeps the true weights, so
  `‖W_i − W_{i−1}‖` and the val-loss trajectory are genuinely honest and catch nothing (recall 0).
  The data-order test is the only check that sees it — the §4.3 defense does work the §4.1 tools cannot.
- **`cyclic_shift` slips one segment (finding F13).** Segment 9's shifted claim scored t/n_t 0.567
  (p 0.023 < 0.05 → significant → not flagged), a by-chance memorization coincidence at that one
  checkpoint — analogous to phase 2's single-checkpoint interpolation slip (C11 / F12). The union
  still rejects (17 other segments flagged), so no verdict moves.
- **Threshold note — deviation D10, approved 2026-08-25 (§5b).** Turning each segment's binomial
  p-value into the union flag needs a significance level; the paper prescribes the *test* but gives no
  cutoff, so α = 0.05 (one-sided) is our rule — the same forced-by-a-gap situation as D3 (outlier margin)
  and D9 (λ cutoff). The raw t/n_t and p-value sit in `data_order.csv` regardless, so the flag is one
  number away from any other level. On the §5b list, provisional → G7 (level + m-segment multiplicity).

Figures: `data_order` (t/n_t vs checkpoint, one line per ordering, over the Binom(n_t, ½) null band)
— 1 in `results/test/phase4-reorder/figures/`. `results/test/phase4-reorder/` also holds
`data_order.csv` (per-checkpoint + pooled, over an n_t sweep {10,30,60,120,all}), `checks.csv`,
`confusion*.csv`, `union_detection.csv`.

### Phase 4b — initialization spoofing and the Appendix-A step-3 init check (base m=4)

§4.3 pins the initialization to the dataset: `W_0 = G_r(s)` with `s = H(H(d₁)…H(d_a)·s_rand)`, so an
honest Prover cannot choose `W_0`. The Verifier recomputes `G_r(s)` from the *claimed* dataset seed
and rejects any transcript whose claimed `W_0` differs (Appendix A **step 3**, `checks.init_check`;
Appendix D's hardness argument — a Prover cannot even find a dataset whose `G_r(s)` matches a *chosen*
init — is **cited, not re-derived**). The attack (`attacks/fake_init.py`) keeps the honestly-trained
tail `W_1..W_m` verbatim and replaces only checkpoint 0. Two arms: `perturbed` (`W_0' = G_r(s) +
δ·N(0,1)`, swept to bracket the comparison tolerance) and `foreign_init` (`W_0' = G_r(s_foreign)`,
another run's init on the same `D`). The check is an **exact comparison** with tolerance `INIT_ATOL =
1e-6` — numerical hygiene, not a calibrated threshold: `W_0` is built on CPU then moved to the device,
so an honest init is bit-exact and atol only absorbs float dust (the role `EPSILON_FLOOR` plays for
Eq. 1). No calibration and no re-execution: step 3 rejects before the expensive retraining step
(App-A step 6), so **ε = n/a**. The data order is untouched, so the attack does not also trip the
App-B test (phase 4a) — this is the isolating step-3 detector. Base **m=4** (detection is
training-depth-independent, so no F6 long-segment constraint).

| arm | claimed-`W_0` max\|Δ\| vs `G_r(s)` | verdict |
|---|---|---|
| **honest A** (true `W_0`) | **0** | **accepted** (0 FP) |
| `perturbed` δ=1e-8 | 5.2e-08 | accepted — miss (< atol) |
| `perturbed` δ=1e-7 | 5.3e-07 | accepted — miss (< atol) |
| `perturbed` δ=1e-6 | 5.3e-06 | **rejected** (crossover = atol) |
| `perturbed` δ=1e-5 … 1e-2 | 5.3e-05 … 5.3e-02 | **rejected** |
| `foreign_init` | **0.144** | **rejected** |

Per-check accounting (`init_match`, over honest A + 7 perturbed + 1 foreign; the spoof taints every
segment, so all m are labelled tampered): union recall **0.75** (24/32) — the 8 "misses" are the
**two deliberately sub-tolerance perturbation arms** (δ ≤ 1e-7), correctly below the float-dust floor;
over the *detectable* arms (foreign + 5 above-atol perturbed) recall is **1.00** (24/24). **0 false
positives everywhere**; honest A **accepted**. `smallest_delta_caught = 1e-6`.

- **The pin is enforced by an exact recompute-and-compare; the only boundary is float dust** (finding
  F14). A perturbation is caught exactly when max\|Δ\| > `INIT_ATOL` — the δ-sweep crosses over at
  δ = 1e-6 (max\|Δ\| ≈ 5.3·δ), and δ ≤ 1e-7 hide, the **reported and expected false negatives** (in a
  bit-exact environment there is nothing smaller to see — the same species as C3's ε → floor).
- **A foreign init avalanches** to deviation 0.144 and is rejected wholesale — the initialization
  analogue of phase-4a's one-byte `byte_edit` (F13), the concrete face of Appendix D's hardness
  argument.
- **Isolated to step 3.** The honest tail means `‖W_i − W_{i−1}‖` for i ≥ 2 and the val-loss
  trajectory are genuinely honest; only the checkpoint-0 recompute sees the spoof, so the run looks
  internally plausible until `G_r(s)` is recomputed.

Figure: `init_deviation` (max\|Δ\| vs δ, log-log, with the atol line, filled = rejected / hollow =
missed, and the foreign-init level as an hline) — 1 in `results/test/phase4b-init_spoof/figures/`. The
directory also holds `init_deviation.csv`, `checks.csv`, `confusion*.csv`, `union_detection.csv`.

### Phase 5 — the Appendix A combined protocol (m=18, 60 steps/segment, warmup = 1 segment)

Phase 5 runs the whole Verifier — Appendix A steps 1–7 plus the A.1 compute ledger — on its own
self-contained transcripts (a fresh honest run A, a held-out run B differing only in `s_rand`, and
one glue attack it builds itself); it never re-runs another phase's experiment. Step 3 recomputes the
init `G_r(s)`; 4a/4c are the §4.2 memorization diagonal and λ bound (4a evaluates only each segment's
Π_i over the ±β window and splices D_v from the shared reference grid — `mem.combine_with_val` — so D_v
is not re-evaluated per window); 4b is the §4.3 data-order test (`checks.sampled_data_order_check`:
`z_i = median ΔM` over a small random-training reference D_t — App-B's *"estimated by sampling"*, A.1's
`α·k` row — with the count lifted from step 4a's windowed Π_i, never provenance); 4d/4e are the §4.1
val-loss and weight-change checks (4d's val-loss trajectory reads the same reference-grid D_v). **A
single D_v grid, built once at all checkpoints, serves 4a/4b/4c/4d** (Appendix A's "the same sample at
every checkpoint"). Every phase-5 verification runs the whole of step 4 (the `run_4b` flag was removed);
step 5 adds σ=2 random segments to Q; step 6 retrains Q and scores Eq. 1 vs ε.
Thresholds are the same held-out calibration on run B the phase experiments use (`val_loss_continuity`
→ 19.32, `weight_displacement` → 8.87, `subtraction_bound` λ → 0.5 — the last coincides with the
constant, **caveat C13**). ε = 1e-6.

**Accept + reject, end to end.** The honest transcript is **accepted** (no check fires, 0 FP —
including step 4b's data-order test, which accepts the honest order at every segment); the glued
transcript (splice after checkpoint 9) is **rejected** — segments 10–18 fire on
`memorization_diagonal` / `weight_displacement` / `subtraction_bound` / `segment_retraining`, and
step 4b's `data_order` **independently flags 7 of the 9 spliced segments** (11, 12, 14–18; 10 and 13
slip by chance — finding F13 — but the union rejects regardless) — and the union verdict agrees with
ground truth (which alone may read provenance).

**Every attack is rejected by its attributed Appendix-A step** (claim tests C19–C21, one transcript
per attack built on the same A/B, verified with the demo's thresholds):

| attack | attributed step | measured | verdict |
|---|---|---|---|
| interpolation (indep-init, branch after 9) | 4a `memorization_diagonal` | flags **7/9** interpolated segments (10–14, 17, 18) | **reject** |
| data subtraction (κ=95%, seg 9) | 4c `subtraction_bound` (λ) | **λ = 0.875 > 0.5** at the attacked segment | **reject** |
| data addition (+5%, seg 6) | 6 `segment_retraining` | Eq. 1 error **0.062 ≫ ε**, and **no cheap check fires** | **reject** |

- **The combined protocol closes every phase's attack, each by the step the paper credits.**
  Interpolation is caught by memorization (the val-loss/weight checks alone miss it — F8/F9); heavy
  subtraction by the λ bound (also caught here by memorization/retraining/val-loss, since κ=95% is a
  gross tamper); and **addition — invisible to every cheap check *and* to memorization (C9) — only by
  retraining a σ-sampled segment.** C21's attacked segment 6 was reached purely through the σ=2 draw
  {6, 7} with **no cheap check flagging it**: the concrete case for Appendix A's expensive step-6
  random spot-check (finding F4).
- **Cost (Appendix A.1) — reported, never rescaled to the paper; now matches A.1's `4α·n·s/3`
  relation.** At **α = 1.0** the Verifier's compute is **≈ 241 % of training** on the honest transcript
  and **≈ 291 %** on the glued one, split **4a 159.3 %, 4b 35.2 %, 4d 35.2 %, step 6 11.1 % / 61.1 %**.
  A **single D_v grid, computed once at all checkpoints**, feeds every step — Appendix A's "the same
  sample at every checkpoint." (i) Step 4b estimates `z_i = median_{d∈D} ΔM(d,W_i)` **by sampling**
  (App-B, `05-init-and-data-order.md:47`) from that grid's small random-training reference D_t (α·k = one
  segment's worth, 35.2 % = 669 %/19), with the count `t_i` lifted from step 4a's windowed Π_i (no extra
  passes). (ii) Step 4a evaluates only each segment's own Π_i over the ±β window and **splices that shared
  D_v in** (`mem.combine_with_val`) instead of re-evaluating D_v per window — halving 4a (318.5 % → 159.3 %).
  (iii) Step 4d's val-loss trajectory reads the same D_v (charged once). So every step-4 inference term is
  O(α·n) — A.1's single `4α·n·s/3` line, not a full α·n·(m+1) matrix. The honest↔glued gap is still step-6
  retraining (the rejected transcript's larger |Q| retrains segments 10–18). At the paper's α = 0.01 the
  step-4 term is ≈ 2.4 % (~A.1's 1.3 %). Reported honestly (raw FLOP ledger in `verify_cost.csv`), never
  compared to the article. **Earlier iterations:** the original full-grid step 4b was ≈ 669 % (total
  ≈ 1033 %/1083 %); sampling `z_i` cut it to ≈ 35 % (total 400 %/450 %); sharing the D_v grid then halved
  4a to reach the numbers above — see finding F15.
- **Faithful to the no-provenance rule.** Every verdict is reached without reading
  `transcript.provenance`; only the evaluation harness reads it, and it agrees with the Verifier.

Result CSVs in `results/test/phase5-verify/`: `verify_checks.csv`, `verify_verdict.csv`,
`verify_cost.csv`, `union_detection.csv`, `confusion*.csv`.

### Analysis — detection probability vs α, the Verifier sampling fraction (m=18, 8 seeds × 16 subsamples)

A **measurement of our own runs** (the D7 category — like the confusion tables — **not** a new method,
**no new §5b deviation**), asked for by the user: how each defense's probability of *catching* an
attack depends on **α = `protocol.alpha`**, the fraction of the claimed data the Verifier computes
losses on (App G.3; paper default 0.01). Not a phase; `experiments/detection_power.py`,
`potd experiment detection_power`. The economy is phase-4a's: **one full LossGrid per transcript,
sub-sampled per α** (no per-α forward pass — every α-dependent statistic is a pure function of the
grid's rows), so the whole sweep is NumPy after the grids. Detection at each (scenario, check, α) is a
mean over **8 training seeds × 16 random α-subsamples** (128 Bernoulli trials/point, Wilson bands);
thresholds are **recalibrated at each α** on a held-out run B subsampled at the same α. **Recall (FN)
and the honest FPR are reported together** — the whole point, since a check with high recall at tiny α
is worthless if its FPR is equally high. α swept over a log grid (`n_t ∈ {1,2,4,8,15,30,60,120,240}`).

| scenario (attack) | detector, and how its recall moves with α | usable operating point |
|---|---|---|
| **subtraction** (κ=50%, mid) | `subtraction_bound` (λ): clean power curve **0.00→0.20→0.46→0.63→0.88** (α 0.008→1.0), FPR flat ~0.02 | large α; at the paper's α=0.01 recall ≈ 0.10 |
| **reorder** (`random_perm`) | `data_order` (App-B): **0.62→0.97 by n_t=4**, plateau ~0.97, but FPR = 1.0 at n_t≤2, <0.05 only at n_t≥15 | α≈0.03–0.06 (n_t=8–15): recall ≥0.97, FPR <0.05 |
| **interpolation** (`shared_init`) | `memorization_diagonal`: recall ~0.98 at **all** α, FPR 0.73→0.05 as α rises | large α (recall trustworthy only once FPR falls) |

- **The FPR panel is load-bearing, not decoration.** At tiny α every check posts a spuriously high
  "recall" *only because its FPR is equally high* — a 1-point-per-segment diagonal argmax (or a
  Binom(n_t=1) test) flags honest and tampered alike. `memorization_diagonal`'s recall on κ=50%
  subtraction *falls* 0.67→0.00 as α grows while its FPR falls 0.73→0.05 in lockstep: it is **blind**
  to bimodal subtraction (phase-3 F.4), and the low-α signal is noise. `data_order`'s FPR crashing
  from 1.0 to <0.05 between n_t=4 and n_t=15 is the same story — the true order cannot beat a 1–2 point
  binomial either.
- **The defenses genuinely differ** (the user's "graph per defense + joint"): λ is a smooth power
  curve; `data_order` is the most **sample-efficient** (near-max recall by n_t=4, once its FPR settles);
  `memorization` catches interpolation robustly (recall 0.98, FPR 0.05 at α=1) but is blind to κ=50%
  subtraction. The **joint** (union of the cheap checks) is a distinct curve per attack — subtraction's
  is a U (low-α noise → λ recovery to 0.88), reorder/interp ride high.
- **The retraining backstop (step 6) is α-independent and 1.00** for the two attacks re-execution can
  catch (subtraction, interpolation) — the guaranteed catch the cheap checks let you *skip* when α is
  large enough; **n/a for reorder** (a pure relabelling is not encoded in the manifest, so re-execution
  reproduces the honest weights — App-B is the inference-only detector, phase 4a).
- **Caveat (same species as C3/C8).** At test scale the model+corpus are tiny, so the curves are
  **qualitative**; the paper-faithful curve (real α=0.01 regime, 20 seeds, GPT-2) is a full-scale item.
  The threshold-calibration and sample-size effects that make the low-α FPR large are exactly what a
  scaled run would tighten. The κ / attack-arm are fixed for the headline (κ=50% is App-F.4's bimodal
  middle); the CSV records all of it, so per-κ / per-arm views are one re-render away.
- **Resource ledger (the user's requirement), `resources.csv`.** Per (seed, scenario, step): wall-time,
  peak RSS, FLOPs (via `cost.py`'s per-token rate), and a nominal cost. Total **56 min / ~3.0e15 FLOP /
  $0.09 nominal** on laptop CPU (8 seeds). The grids are **compute-bound** (~131 s each — the model's
  large vocab projection is ~20M FLOP/token), so `grid_A`+`grid_B` are the irreducible ~262 s/seed;
  `grid_attacked` is built by **splicing only the checkpoints the attack changed** into a copy of
  grid_A (subtraction 138 s→7 s; verified bit-identical to a full recompute). The run is **strictly
  sequential** (no parallelism — local CPU), **overwrites each seed's transcripts** (disk peaks at one
  seed), frees grids/models with `gc.collect()` each iteration, aggregates as flat running counts, and
  **checkpoints the CSVs after every seed**. Peak RSS **plateaus** at ~0.98–1.07 GiB across the 8 seeds
  (the `resource_breakdown` figure's right panel) — the frees hold, memory does not explode.

Figures (`results/test/analysis-detection_power/figures/`): `detection_vs_alpha-{subtraction,reorder,
interpolation}` (per-defense recall + joint + backstop, twin FPR panel), `detection_joint` (the three
scenarios' joint overlaid), `resource_breakdown`. CSVs: `detection_power.csv`, `detection_joint.csv`,
`resources.csv`. 11 unit tests (`tests/unit/test_detection_power.py`); `test_figures.py` skip-set +3.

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
- **F10.** Uniform interpolation contradicts the declared LR schedule, leaving a signature the §4.1
  weight-change check does **not** use. The fabricated displacements are **exactly constant** — raw
  ‖W_i − W_{i−1}‖ is pinned at 36.4324 for all 13 tail checkpoints of the m=18 `interp-independent`
  run — while the cosine schedule implies they should decay, so displacement-per-LR rises
  **monotonically ~8×** through the tail (71k → 592k). But §4.1 scores a *local* outlier z, which is
  blind to a smooth monotone trend: at m=18 with the held-out threshold 8.87 it flags **0 of the 9**
  interpolated segments (max tail z 1.87). Interpolation is caught by **memorization** (F8), not here.
  A dedicated trend/constancy test — the disp/LR monotone rise, or the raw-displacement constancy
  directly (which needs no LR normalization) — would catch the whole tail, but that would make the
  weight-change family **beat an attack the paper explicitly describes as defeating it**, so it stays
  a documented finding, not a check (**T16 decided document-only, 2026-08-26**).
- **F11.** **The data-subtraction λ bound depends on the paper's unspecified step convention
  (ambiguity #3).** `resample_retained` holds the declared step count fixed and refills the segment
  by cycling the retained subset, so more subtraction is purely more dropped mass and λ rises cleanly
  and monotonically (κ 0→95% gives λ 0.00→1.00 at the middle segment). `fewer_steps` cuts the
  optimizer-step count with κ, so at κ=95% the segment trains for only **3 steps** — below Adam's
  momentum horizon (F6) — and memorization weakens for *every* claimed point, retained and dropped
  alike, so λ stops rising and turns **non-monotone** (0.875 → 0.833). Detection is unaffected (the
  union rejects both), but a Prover choosing `fewer_steps` makes λ a looser, noisier estimate of κ.
  Reported, not corrected — the paper does not fix the convention. Analogous to F2 for addition.
  **Figure 7 is `lambda_vs_kappa` (x = κ at a fixed attacked segment), not a checkpoint trajectory.**
  A `lambda_over_checkpoints` framing (track one attacked segment's λ forward over checkpoints) was
  tried and reverted: λ is built on `ΔM`, a *change-across-boundary* increment, so for j > i the
  claimed segment's points are no longer being trained and their ΔM is dominated by **forgetting**,
  not by the retained/dropped split. Measured on a diagonal-capable run: the *honest* forward line
  λ(Π₁, W_j) runs 0.12, 0.21, **1.67, 3.12, 3.21, 2.62** (diverges, not "flat near 0"), and even a
  κ=95% attack tracked forward climbs to ~2 rather than settling at 0.95. The bound is only defined
  at the segment's own boundary W_i; the faithful reproduction sweeps κ there and reads off the
  dashed λ=κ tight-bound line (near 0 at κ=0, above the line for κ>0). λ mildly exceeding 1 at κ=95%
  (edge segments: 1.125) is expected — an *upper-bound estimate* on κ, loose/vacuous near total
  subtraction, and noisier at single-seed α=1.0; the 20-seed sweep (G8) tightens it.
- **F12.** **At m=18, warmup length and glue/interp completeness flip from the m=8 picture — all
  small-scale effects.** (a) The Appendix-E "11.1% warmup" spans `0.111·m` segments: <1 at m=8 but
  **2 at m=18**, so segment 1 trains entirely at the coldest LR and its ΔM increment is beaten by
  segment 2's higher-LR one — the honest diagonal drops to 0.944 and segment 1 false-positives
  uniformly across every transcript. Pinning the memorization config's warmup to **1 segment**
  restores a perfect 1.000 diagonal at zero extra compute (a shorter warmup *and* doubling the steps
  were both measured to fix it; the paper's 1000-step segments are immune). (b) With that fix,
  **glue-ing is now caught completely** at m=18 (9/9 spliced segments — Fig 4's clean diagonal
  cut-off), where the m=8 run missed one segment: the m=8 "interpolation complete, glue-ing not"
  contrast inverts. (c) Shared-init interpolation instead lets a **single** checkpoint slip
  (segment 13 here), scale-fragile in *which* one, without changing the verdict — so interpolation
  is no longer claimed to be caught *completely* at test scale. All three attacks stay rejected with
  zero false positives.
- **F13.** **The reorder attack is caught only by the Appendix-B data-order test, and one byte
  suffices.** (a) A reorder / substitution attack keeps the honestly-trained weights and re-labels the
  claimed order, so the §4.1 weight-change and val-loss checks are blind (recall 0) — the App-B
  data-order test is the *sole* detector, confirming the §4.3 defense does work the §4.1 tools cannot.
  (b) A single flipped byte (`byte_edit`) yields an order as unrelated to the weights as a global
  shuffle (pooled t/n_t 0.487 vs `random_perm`'s 0.501; pooled p 0.95 vs 0.47) — the concrete face of
  the Section-4.3 uniqueness / avalanche property. (c) `cyclic_shift`'s segment 9 slips the
  *per-segment* test by chance (t/n_t 0.567, p 0.023 < 0.05) while the pooled test (p 0.85) and the
  union both reject decisively — a single-segment slip like the phase-2 interpolation one (C11),
  scale-fragile in *which* segment. All measured on the 60-step config (App-B needs a real diagonal,
  finding F6); the paper's 1000-step segments are deep in the reliable regime.
- **F14.** **The §4.3 initialization pin is a deterministic exact-comparison defense, and its
  detection boundary is float dust, not a tuned threshold.** (a) The Verifier recomputes `W_0 = G_r(s)`
  from the claimed seed and rejects any deviation above `INIT_ATOL` (App-A step 3) — with no
  calibration and no re-execution (ε n/a), unlike every earlier phase. (b) A perturbation of the
  certified init is caught iff max\|Δ\| > `INIT_ATOL`: the δ-sweep crosses over at δ = 1e-6 (max\|Δ\|
  ≈ 5.3·δ), and sub-tolerance perturbations are the expected, reported false negatives — the boundary
  the sweep exists to measure, the same species as C3's ε → floor at test scale. (c) A foreign run's
  init (a different `s_rand` on the same `D`) avalanches to deviation 0.144 and is rejected wholesale
  — the initialization analogue of phase-4a's one-byte `byte_edit` avalanche (F13), the concrete
  demonstration of Appendix D's hardness argument. The attack leaves the honest tail intact, so the
  §4.1 weight/loss checks on the interior segments are genuinely honest and step 3 is the sole
  isolating detector.
- **F15.** **The App-B data-order test is O(α·n) in verification when `z_i` is estimated by sampling —
  the paper's A.1 relation — not O(α·n·m).** App-B's reference `z = median_{d∈D} ΔM(d,W_i)` is qualified
  *"(estimated by sampling)"* (`05-init-and-data-order.md:47`), and A.1 budgets it as the small "random
  training points: α·k" row inside the single step-4 term `4α·n·s/3` (≈ 1.3 % at α=0.01). The
  *verification* tests **one claimed order**, so it needs only a small random-training reference D_t
  (α·k, at every checkpoint) for `z_i` and lifts the count from step 4a's windowed Π_i. Building instead
  the phase-4a *experiment's* full grid — every training point at every checkpoint, α·n·(m+1) — cost
  ≈ 669 % (≈ (m+1)/2 ≈ 9.5× over budget): that grid is inherent to the **experiment**, which sweeps
  *many* candidate orders by regrouping one grid, but is wasted in the verification. Estimating `z_i` by
  sampling brings step 4b to ≈ 35 % and the whole Verifier to ≈ 400 %/450 % at α=1.0, every step-4
  inference term O(α·n). The sampled `z_i` is the exact median when the reference is the whole training
  set (`test_data_order.py`), so this is a faithfulness alignment, not a method change — reference stays
  median-over-D_train (never D_v, which would break the Binom(½) self-calibration); the experiment keeps
  its full grid.
  **The same "compute D_v once" principle then halves step 4a.** Step 4a is already ±β-windowed
  (Appendix A step 4a, β=2 — not a full grid), but it re-evaluated the *same* D_v sample inside every
  segment's window (~18×), so D_v was exactly half of 4a's 318.5 %. Since Appendix A says D_v is "the
  same sample at every checkpoint," each segment now evaluates only its own Π_i and splices D_v from the
  single all-checkpoints reference grid (`mem.combine_with_val`, bit-identical splice) — **4a 318.5 % →
  159.3 %, total 241 %/291 %** at α=1.0. So a single D_v grid feeds 4a/4b/4c/4d, D_v paid once. (Also:
  the `run_4b` flag — a leftover from before 4b existed — was removed; phase-5 verification always runs
  step 4b.)

---

## 5. Caveats

| id | caveat |
|---|---|
| **C1** | **Resolved — the prediction held (T2 + T17 done).** Displacement/val-loss outlier statistics are LR-normalized, which removed a systematic warmup false positive and strengthened the glue signal (z 40 → 320). The residual thin margin — honest max \|z\| **3.89 against a threshold of 4.0** in the addition config — was attributed to m=8 making a ±4 window non-local, and re-running at m=18 confirms it. See §4.0 for the measured table: the margin widens 1.23 → **1.62** and the false positive disappears. Two follow-ups the re-run surfaced are open, also in §4.0. |
| **C2** | **Resolved for phase 2 (task T1 done).** `z_threshold = 4.0` was a guess; thresholds are now calibrated from a **held-out** honest run via `checks.calibrate_thresholds`, exactly as ε is calibrated from honest re-executions. Calibrating on the transcript under test would zero its false positives by construction, so the held-out run matters. Measured: `val_loss_continuity` needs **25.6**, so 4.0 was far too tight and was the source of the phase-1/2 false positives; `weight_displacement` needs 4.60, so the guess was about right there. **Phases 1a/1b now calibrate the same way (T17 done):** phase 1a calibrates on run B, which it already builds as splice material; phase 1b trains a held-out run B for the purpose. `--no-holdout-calibration` restores the fixed z=4.0 for before/after comparisons. |
| **C3** | **Resolved for now** (real ε = full-scale G2/G9). ε is degenerate under strict determinism (honest error exactly 0 ⇒ ε = floor). It only becomes a real calibrated threshold in realistic mode on GPU. All Phase-1 ε results are therefore qualitative. |
| **C4** | **Resolved — faithful to the paper** (G9). `retrain_forward=False` (the paper's single-segment attack) leaves the attacked transcript inconsistent after the attacked segment. Those segments are labelled `excluded` and scored neither way. `retrain_forward=True` builds a consistent tail at higher cost. |
| **C5** | **Resolved — by design** (G9). The retraining check is run on a chosen few segments, so its recall is over *examined* segments. `tampered_coverage` is always reported alongside (0.50 in phase 1a). |
| **C6** | **Resolved for now** (real pools = full-scale G3/G9). Test-tier pools are offline stand-ins: `same_dist` = Shakespeare `val.bin`, `other_dist` = this repo's Python source. Reduced/paper tiers point at a held-out OWT slice and the Pile's GitHub component — config-only change. |
| **C7** | **Resolved for now** (paper-granularity check = G5/G9). Three `larger_batches` arms are arithmetically inexpressible at test scale and are **reported as skipped**, never silently dropped. All four combinations are feasible at paper granularity (asserted by test). |
| **C8** | **Resolved.** The base test tier is m=4 (a pure code-exercise); phases 1a/1b and **now phase 2** all run at **m=18**, the paper's value, so local statistics are comparable across phases. Raising phase 2 from m=8 to m=18 surfaced a segment-1 warmup artifact, fixed by pinning its warmup to 1 segment (finding F12, §3). Statistics are still noisier than at paper scale — the model and corpus are tiny — so the scaled runs remain the real test. |
| **C10** | **Resolved — faithful, calibration-free** (magnitude-threshold tuning = G7/G9). The phase-2 `memorization_diagonal` check flags a segment when its ΔM margin is negative, i.e. the peak is in the wrong place. That criterion is principled (not a tuned z-score) and needs no calibration, but it is binary per segment; a margin *magnitude* threshold is available and untuned. |
| **C11** | **Resolved for now** — the union verdict rejects the arm regardless (slipped-checkpoint detection = phase 4/G9). At m=8, memorization missed the *final* interpolated checkpoint of the shared-init variant (that checkpoint literally *is* run B's real final weights — its memorization is genuine, just for the wrong dataset). **At m=18 which checkpoint slips is scale-fragile:** none at warmup=120, a single mid-tail one (segment 13) at warmup=60 (finding F12) — always with the arm still rejected. Detecting the slipped checkpoint needs the data-order test (phase 4) or retraining. |
| **C12** | **Resolved for now** (arrangement fixed at reduced-tier G7/G9). **Phase 2's held-out run is not fully held out.** Run B is the threshold reference *and* the glue source *and* the interpolation target, so its checkpoints are inside the transcripts being judged — phase 1a shares this, phase 1b trains its own. **Measured (§4.1): no effect.** B's thresholds land at the median of five uninvolved honest runs, no transcript-level verdict moves, and the one segment-level verdict that moves is calibration-run noise. Kept as is at test tier; the arrangement is decided at reduced tier, **task G7**. |
| **C9** | **Resolved (T9 done in phase 3).** The paper's claim that memorization *cannot* detect data addition is now measured: an addition-attacked segment still peaks on the ΔM diagonal (hit, margin 0.091 ≥ the honest 0.076 — the claimed points were all trained, indeed for more steps; the added points are undisclosed and unaddressable within `D`). Memorization is blind to addition, which is why phase 1b catches it with the §4.1 tools. Tested on the 60-step subtraction config, since the 20-step phase-1b transcripts have no working diagonal (F6). `experiments/subtraction.memorization_vs_addition`. |
| **C13** | **Resolved for now** — a genuinely data-driven λ threshold is a full-scale item (**task G8**). **The phase-5 verify λ detection threshold coincides with the uncalibrated constant at test scale.** Held-out run B's honest windowed λ tops out at 0.333, so the calibrated `subtraction_bound` threshold is `0.333 × 1.5 = 0.500` — numerically identical to `LAMBDA_THRESHOLD` (the fallback), with the `0.1` floor not binding. The calibration **does** run (verified by re-running it against the demo's run B); this is a coincidence, **not** a silent fallback, and detection is unaffected: honest A's λ ≤ 0.29 (0 FP) versus the glued tail's 0.75–1.08 (all flagged), a wide margin the exact cut-off does not decide. Same species as **C3** (ε → floor at test scale): a real, *distinguishable* calibrated λ needs the full-scale run (α=0.01, the 20-seed sweep — task G8), where honest λ will not land on 0.5. Two residual notes carried to G8: from `thresholds_used` alone a calibrated 0.5 is indistinguishable from a fallen-back 0.5, and `checks.resolve_threshold` would fall back to 0.5 *silently* were the λ calibration ever to return an empty dict — neither affects the test-tier verdict. |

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
| **D9** | **Held-out calibration of the λ *detection* threshold** for `subtraction_bound` (`max honest λ × THRESHOLD_MARGIN`, floored at `LAMBDA_FLOOR=0.1`). The paper reports λ as a continuous *bound*, never a cut-off, but the union verdict needs a per-segment flag, so some rule was unavoidable — the same forced-by-a-gap situation as D3, and the same held-out methodology. | **approved 2026-08-23.** Forced by a gap; the rule (margin, λ-floor) is ours. The λ table records the raw λ per (κ, mode, p), so the bound itself is always available without the threshold |
| **D10** | **α = 0.05 flag level** for the Appendix-B data-order test (`ORDER_TEST_ALPHA`, one-sided `binomtest(t, n_t, ½, alternative="greater")`). The paper prescribes the *test* but gives no significance cutoff, and the union verdict needs a per-segment flag, so some rule was unavoidable — the same forced-by-a-gap situation as D3 and D9. Semantics are inverted from the usual alarm convention: a segment's claim is **accepted** when its p-value is *significant* (its own points memorized → p < α), and **flagged** when it sits on the Binom(n_t, ½) null (p ≥ α). | **approved 2026-08-25.** Forced by a gap; the level (0.05) and the one-sided direction are ours. `data_order.csv` records per-segment and pooled t/n_t and the raw p-values over the n_t sweep, so the flag is one number away from any other α. **Provisional:** the level, and whether m-segment multiplicity needs a correction, are fixed once at reduced tier and carried to the paper run — **task G7** (its weak point: a per-segment α over m segments has no family-wise correction; honest A drew 0 FP at m=18, untested at paper scale) |

D3–D7, D9 and D10 are either forced by something the paper leaves unspecified or are measurement rather
than method. D1 and D2 are genuine additions to the paper's defenses; they were built before this
rule existed, put to the user on 2026-08-18, and **approved as the primary statistics**.

**The standing consequence, which every report must keep visible:** because the weight-change and
val-loss checks score an LR-normalized statistic, their recall and false-positive rates are **not
directly comparable to Figures 4 and 6**, whose checks score the raw quantity. The raw columns are
recorded on every run (`displacement`, `val_loss_increment`) so the comparable numbers can be
produced at any time without retraining. Finding F10's *displacement-per-LR* framing exists only
because of D1 and would not survive its removal (the raw-displacement constancy it also rests on
does survive, being un-normalized).

**Phase 4b adds no deviation.** The step-3 init check is the paper's own recompute-and-compare, so it
introduces no new rule: `INIT_ATOL` is numerical hygiene (an honest `W_0` is bit-exact; atol only
absorbs float dust, exactly like `EPSILON_FLOOR` for Eq. 1 — deviation D6's category, not a tuned
threshold), and the `init_deviation` figure is presentation-only (a view over our own CSV with no
paper counterpart, the same standing as D8). Neither goes on the list above.

## 6. Open paper ambiguities (flagged, both branches implemented where relevant)

1. `n_v` — unspecified. Default `k`.
2. Appendix F's "100% data" for GPT-2 memorization plots would cost more than training at paper
   scale; α stays a knob (default 0.01, the value used for the attack figures).
3. Data-subtraction step-count convention — unspecified. **Both implemented and reported; they give
   materially different λ behaviour** (`resample_retained` clean and monotone, `fewer_steps`
   non-monotone at κ=95% — finding F11).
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
- [x] T21. **Done.** Phase 2 figures — memorization heatmaps (`ΔM`, one per transcript), plus
      val-loss, displacement and the forgetting curve. **Only `ΔM` is auto-rendered** (2026-08-20):
      it tracks the diagonal (finding F7) while bare `M` drifts its peak to the end of training and
      carries no verification signal, so the `M` heatmap and `M`-over-time line plot were dropped —
      `figures.MEMORIZATION_FIGURE_KIND`. `memorization_matrix.csv` still records both `kind`s and
      the figure functions still accept `kind="M"`, so the choice is presentation-only and reversible.
- [x] T23. **Done — axis convention checked against the article.** The paper indexes these plots by
      **checkpoint**, never by segment: Figure 6's caption uses both words for one position
      (*"Plotting weight-changes between checkpoints, a Verifier can see a suspicious spike at the
      attacked segments"*), which is consistent because `R(W_{i−1}, Π_i) → W_i` makes segment `i`
      exactly the interval ending at checkpoint `i`. Same values, same positions — a labelling
      difference only. `displacement` now says `checkpoint i (change from W_{i-1} to W_i)`.
      The check also found a **figure type we were missing**, now added: `memorization_over_time`,
      the same grid as the heatmap read as lines over absolute checkpoints — Fig 4-right
      (*"average ℳ for each data segment across time"*) and Fig 6-left. Renders from the existing
      `memorization_matrix.csv`; no new measurement. 34 figures at the time, up from 26; back to
      **26** after the bare-`M` heatmap and line variants were dropped 2026-08-20 (ΔM only — see T21).
- [x] T22. **Done (2026-08-26).** Re-rendered every figure from the current m=18 held-out CSVs with
      `potd figures --tier test` — **56 figures** across phases 1a/1b/2/3/4a/4b, replacing the stale
      pre-C1 `m=8 · fixed z=4` set (the CLI is decoupled from training, so the render is seconds).
      Phase 4a's `data_order` figure was regenerated by re-running `potd experiment reorder` first —
      its results were not on this disk (`results/` and `transcripts/` are gitignored, so another
      session's artifacts are never assumed present); phase 5 has no paper figure by design. Figures
      are gitignored, so this is a local-artifact refresh, not a committed change.

**Before the reduced/paper runs**
- [x] T1. **Done.** Calibrate `z_threshold` from a held-out honest transcript (caveat C2).
- [x] T2. **Done.** Phases 1a/1b re-run at m=18; the C1 margin widened as predicted (addition
      config 1.23 → 1.62, false positive gone) — see caveat C1 and the §4.0 table.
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
- [x] T9. **Done (caveat C9 resolved).** `experiments/subtraction.memorization_vs_addition` +
      `test_memorization_cannot_detect_data_addition`: an addition-attacked segment still peaks on the
      ΔM diagonal, so memorization is blind to addition. Built on the 60-step config, *not* the
      20-step phase-1b transcripts (their diagonal is broken by F6, which would have confounded it).
- [x] **T10. Phase 3 — DONE.** PBQ/FBQ/λ vs data subtraction, m=18, held-out λ calibration (D9):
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
- [x] **T11 (4a). Phase 4a — DONE.** App-B binomial data-order test + reorder / substitution attack
      (`random_perm` / `cyclic_shift` / `byte_edit`), m=18. New: `potd/metrics/data_order.py`
      (the App-B statistic on a regrouped honest grid, `scipy.stats.binomtest`),
      `potd/attacks/reorder.py` (honest weights + fabricated claimed order, no retrain),
      `potd/experiments/reorder.py`, `configs/experiments/reorder-test.yaml`,
      `checks.data_order_check`, `evaluation.ground_truth` `reorder` branch,
      `figures.data_order_figure`, `spec.ProtocolSpec` `n_t` / `order_test_c`. Result in §4:
      `data_order` recall 0.981, 0 FP; all three attacks rejected, honest accepted; finding F13.
      **Integration hooks DONE 2026-08-26** (were deferred behind the phase-5 lock): the provisional
      constants (`REORDER_KINDS`, `ORDER_TEST_ALPHA`/`_C`, `N_T_DEFAULT`, `N_T_SWEEP`) moved from
      `metrics/data_order.py` to `constants.py` (importers `attacks/reorder.py`, `experiments/reorder.py`
      repointed; `data_order.py` imports the two it defaults on) + `PHASE_OF["reorder"] = "phase4"`;
      `cli.py` now has the `reorder` experiment branch (+ `--n-t`, generalized the epsilon-n/a message
      to cover the inference-only detector) and `data_order` / `init_deviation` in the `--only` help.
      303 unit+smoke green; CLI branch smoke-run end to end. Deviation **D10**
      (α=0.05 flag level) **approved 2026-08-25**, on §5b (provisional → G7).
- [x] **T11 (4b). Phase 4b — DONE.** Init-spoofing attack (`attacks/fake_init.py`: perturbed δ-sweep +
      `foreign_init`, both replacing only checkpoint 0) vs the App-A **step-3** init check
      (`checks.init_check`, recompute `G_r(s)` and compare, `INIT_ATOL = 1e-6`; App-D hardness cited).
      New/edited: `evaluation.ground_truth` `init_spoof` branch, `experiments/init_spoof.py`,
      `configs/experiments/init-spoof-test.yaml` (base m=4), `figures.init_deviation`, `cli` `init_spoof`
      branch (+ `--deltas`), and `verify.py` step-3 now **delegates** to `checks.init_check` (single
      source of truth). Constants moved to `constants.py` (`INIT_ATOL`, `INIT_SPOOF_KINDS`,
      `INIT_PERTURBATION_DELTAS`, `DEFAULT_FOREIGN_S_RAND`; `PHASE_OF["init_spoof"]="phase4b"`). Result
      in §4: honest **ACCEPT** 0 FP; perturbed crossover δ=1e-6=atol; foreign **REJECT** (dev 0.144);
      finding **F14**; no new §5b deviation. 18 unit + 7 claim green.
- [x] **T12. Phase 5 — DONE (test tier).** `potd/verify.py` (App-A steps 1–7), `potd/cost.py`
      (the A.1 FLOP ledger, verifier % of training), `potd/experiments/verify.py` +
      `configs/experiments/verify-test.yaml`, `potd verify` / `potd experiment verify`. Runs the whole
      Verifier on its own honest A / held-out B / self-built glue attack: honest **accepted** (0 FP),
      glued **rejected**, cost measured (§4). The per-attack rejection matrix is now green — claim
      tests **C19–C21** build an interpolation / subtraction / addition transcript each and assert the
      attributed step (4a memorization / 4c λ / 6 retraining) rejects it (no longer skipped). **Step 4b
      (data-order) is now wired live** to the phase-4a App-B test (`verify.data_order_results` →
      `checks.data_order_check` on the Verifier's own α-sample-of-D grid; enabled in the demo via
      `run_4b`, charged its own forward passes to step 4b) — claim test **C23** asserts it accepts the
      honest order (0 FP) and independently flags the glued tail; step 3 (init) is delegated to
      `checks.init_check` by phase 4b. Held-out λ threshold coincides with the constant at test scale
      (**caveat C13**). Genuinely data-driven λ, α=0.01 cost and 20-seed sweeps are full-scale (G8).
- [ ] T13. Paper-exact end-to-end run (see cost estimate below).

- [x] T16. **Closed — document-only (decided 2026-08-26).** A trend/constancy test on
      displacement(-per-LR) would catch the whole interpolated tail (finding F10), but it makes the
      §4.1 weight-change family beat an attack the paper explicitly describes as defeating it — an
      unapproved improvement on the paper — and interpolation is already caught by memorization (F8),
      so the check would change no verdict. Kept as finding F10, not built. (If ever wanted: a
      held-out-calibrated trend check, off by default with the raw trend already in
      `displacement.csv`, as a new §5b deviation.)
- [x] T17. **Done.** Phases 1a/1b now calibrate thresholds on a held-out honest run (1a on run B,
      1b trains its own), so all phases report comparable, out-of-sample false-positive rates — see
      caveat C2. `--no-holdout-calibration` restores the fixed z=4.0 for before/after comparisons.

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
| `results/test/analysis-detection_power/` | detection-vs-α analysis: detection_power.csv, detection_joint.csv, resources.csv (its transcripts are overwritten each seed and cleaned at the end — nothing to keep) |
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
