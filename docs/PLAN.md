# Reproducing "Proof-of-Training-Data" (arXiv:2307.00682) — GPT-2 experiments

> **This is the plan as approved, kept verbatim apart from this header.** It is the statement of
> intent; it is *not* the status. For what has actually been built, what was measured, which
> assumptions turned out to matter, and what is left — read **`docs/PROGRESS.md`**, which is the
> live document. Where the two disagree, PROGRESS.md wins and says why.
>
> Status at last update: phases 0, 1a, 1b, 2a, 2b complete; phase 3 is next. No GPU spent.
> Paper notes are split by phase under `docs/paper/` — see `docs/paper/00-index.md`.

## Amendments

Changes agreed after this plan was approved. The body below is unedited except where an amendment
names a line; this section is where the diff to the original intent lives.

### 2026-08-18 — no unapproved improvements on the paper

This is a reproduction, so the method under test is the paper's, not a better one. **Do not invent,
sharpen or "fix" anything the paper describes — new statistics, normalizations, extra checks, tuned
thresholds, changed criteria — without the user's explicit, up-front approval.** Where the paper is
silent, implement the branches and report the ambiguity rather than picking whichever performs
better. Only the user may relax this, and only per improvement.

Deviations that already exist are inventoried in `docs/PROGRESS.md` §5b, each marked approved or
awaiting review. Nothing joins that list without asking first: every deviation makes our numbers
non-comparable to the article's, which is the thing the whole project is for.

### 2026-08-18 — one home per path and per constant

Two module names collided with top-level directories and made "where does this go?" ambiguous, so
`potd/config.py` became `potd/spec.py` and `potd/data.py` became `potd/datapoints.py`; the tree in
this document still shows the old names as approved. Added `potd/paths.py` (every directory and
on-disk filename, plus the rule for where new corpora, pools and configs go) and
`potd/constants.py` (thresholds, protocol defaults, run labels). The repo root had four separate
definitions, one of them named `config_root()` in `trainer.py`; `HONEST = "A"` had three. Behaviour
is unchanged: same 204 unit+smoke passing, same 55/5 on the claim suite, the 5 red still the open
C1 follow-ups.

### 2026-08-18 — structure audit: this document states intent, never as-built

Two blocks here read as descriptions of the repo but are approved intent, and had already drifted
from it (the `potd/` tree names four modules that do not exist and misses four that do). Both are
now labelled in place and point at the single source of truth — `docs/PROGRESS.md` §2 for the
codebase, `configs/tiers/*.yaml` for the tiers. No numbers or intent were changed.

### 2026-08-18 — figures are a standing deliverable

Every phase now produces **figures alongside its raw tables**, rendered by `potd figures` from
`results/<tier>/<phase>/*.csv` into `results/<tier>/<phase>/figures/`. One figure per quantity, in
the paper's plot types, so a phase can be compared against the article by eye rather than number by
number. `potd/figures.py` holds the renderers; it reads rows and nothing else, so it never re-runs
an experiment and never imports a model.

**The "no figure extraction" rule is unchanged and is not what this relaxes.** It means: never read
values off the article's plots. The article is what our numbers are compared *against*, never a
source of numbers. Rendering our own measurements in the same plot types is a different act and is
what this amendment adds.

Figures carry a provenance subtitle — tier, `m`, steps/segment, `k`, determinism mode and the
thresholds in force — so a plot can never be mistaken for one from another configuration.

## Context

**Paper:** Choi, Shavit & Duvenaud, *Tools for Verifying Neural Models' Training Data* (arXiv:2307.00682).
It defines a **Proof-of-Training-Data (PoTD)** protocol: a Prover publishes a training transcript
`T = {D, M, 𝒲}` (dataset, hyperparameters, checkpoints `W₀…W_m=W*`) and a Verifier, spending ~1.3% of
training compute, decides whether that data really produced those weights. The paper contributes three
families of *defenses* (§4.1 PoL tools, §4.2 memorization tests, §4.3 hash-derived init + data order),
composes them into a **combined protocol (Appendix A)**, and empirically breaks/defends four **attacks**
(glue-ing, interpolation, data addition, data subtraction) on **GPT-2 124M / OpenWebText**.

**Goal.** Reproduce the GPT-2 half of that empirical section on top of the nanoGPT copy in this repo,
incrementally: infrastructure first, then one defense at a time, each defense tested by one attack at a
time, with an approval gate after every attack. Every phase ends with raw numbers for you to compare
against the article yourself (no figure extraction), plus a `pytest` per paper claim. Code must stay
modular so the model (GPT-2 → Pythia), the corpus, and every protocol parameter are config swaps.

**Decisions already made (from our Q&A):**

| Decision | Choice |
|---|---|
| Full-scale compute | Rented cloud GPUs (`torchrun` DDP); local Mac = test tier only |
| Scale fidelity | Tiered: **reduced** run at the end of each phase; **paper-exact** once at the end |
| Data | Validate protocol on Shakespeare; OpenWebText (+ Pile-GitHub) for full scale |
| Reporting | Raw CSV/JSON + markdown tables + **paper-style figures** (`potd figures`) + one `pytest` per claim; you do the article comparison |
| Phase order | infra → §4.1 PoL → §4.2 memorization → §4.2 λ subtraction → §4.3 data order → App-A combined |
| Attack cost | Real second run B for glue/interpolation; data addition = single-segment retrains only |
| Transcripts | Full state (model+optim+RNG), optimizer state pruned once a segment is no longer retrainable |
| Determinism | Two modes: strict-deterministic (test tier, exact assertions) and realistic GPU noise (full scale, ε calibrated) |

## Environment findings that force work up front

- Repo is an **unmodified karpathy/nanoGPT** at `3adf61e`. No tests, no `requirements.txt`, no CI.
- **No GPU here** (Apple M5 Pro, 18 cores, 48 GB RAM, 855 GB free), **torch not installed**. Only Python
  **3.14.7** exists (no uv/pyenv/brew-python) — but I verified on PyPI that **torch 2.13.0 publishes
  `cp314` macOS-arm64 wheels**, as do numpy 2.5, tiktoken 0.13 and scipy 1.18, and `datasets` is pure
  Python. So Phase 0 needs only `python3 -m venv .venv` — **no new interpreter, no brew install**.
  `transformers` is *not* required (it is only used by `model.py:207 from_pretrained`, which PoTD never
  calls — init always comes from `G_r(s)`).
- torch 2.13 consequences for the new code: `torch.cuda.amp.GradScaler` (`train.py:196`) is gone → use
  `torch.amp.GradScaler`; `torch.load` now defaults to `weights_only=True` → transcripts must load with an
  explicit flag; `torch.use_deterministic_algorithms(True)` is unreliable on **mps**, so the strict-
  deterministic test tier runs on **cpu** and mps is exercised only in realistic mode.
- `train.py:286` writes a **single `out_dir/ckpt.pt`, overwritten** each eval, and only when
  `val_loss < best_val_loss or always_save_checkpoint`. The protocol needs **all m+1 checkpoints
  retained, segment-aligned** → new trainer, not a patch.
- `train.py:116 get_batch()` samples **random offsets** into a memmap. The protocol needs a **discrete,
  ordered dataset** `D` of hashable datapoints so `H(d₁)∘…∘H(d_n)`, `G_p(s)`, disjoint segments `Π_i`,
  and per-datapoint `L(d,W)` are all well defined → deterministic index-based loader.
- `configurator.py` is `exec`'d and asserts `type(new) == type(old)` (an int-defaulted key can't take a
  float). Too fragile for nested protocol config → dataclass + YAML config, with nanoGPT's `model.py`
  reused untouched.

## Architecture

**This repo becomes the PoTD project; nanoGPT is its basis, not a parallel codebase.** Per the
user's instruction ("I don't want to duplicate code or have multiple model/data"), nanoGPT's GPT
network is *vendored into* `potd/models/nanogpt.py` and everything nanoGPT had its own version of
is deleted rather than kept alongside:

| Removed | Superseded by | Why it could not be reused |
|---|---|---|
| `train.py` | `potd/trainer.py` | random memmap offsets; single overwritten `ckpt.pt` |
| `configurator.py` | `potd/config.py` | `exec`'d into globals; `type(new)==type(old)` assert |
| `model.py` | `potd/models/nanogpt.py` | merged in; needs seeded `G_r(s)` init + per-datapoint loss |
| `config/*.py` (7) | `configs/tiers/*.yaml` | nanoGPT-style flat configs |
| `sample.py`, `bench.py`, both notebooks, `assets/`, `data/shakespeare_char/` | — | unreachable from the protocol |

Kept and reused as-is: `data/shakespeare/prepare.py`, `data/openwebtext/prepare.py`, `LICENSE`
(MIT, attribution retained in the README and the vendored model header). Dead nanoGPT methods
(`from_pretrained`, `generate`, `crop_block_size`) were dropped with the merge — a transcript must
start from `G_r(s)`, never from published weights, which also removes the `transformers` dependency.
`GPT.__init__` no longer self-initializes from global RNG, since `G_r(s)` is the only legal init.

> The tree below is the **intended end state**, including modules later phases add (`verify.py`,
> `attacks/data_subtraction.py`, `reorder.py`, `fake_init.py`). It is not a map of what exists —
> for that, and only that, see `docs/PROGRESS.md` §2.

```
potd/
  config.py        # dataclasses: ModelSpec, DataSpec, TrainSpec, ProtocolSpec, AttackSpec, ExperimentSpec
                   #   + YAML load, tier inheritance, dotted CLI overrides (--train.max_steps=100)
  registry.py      # MODEL_REGISTRY / DATA_REGISTRY name -> builder. Add 'pythia-*' later, no core edits.
  models/nanogpt.py# the GPT network (vendored from nanoGPT) + its ModelAdapter: seeded
                   #   init_parameters(G_r), per_datapoint_loss, flat_param_vector, optimizers
  seeds.py         # §4.3: H = sha256; seed_from_dataset(hashes, s_rand); G_r -> W0; G_p -> permutation
  data.py          # DatapointIndex: packed token file -> n non-overlapping records of block_size+1 tokens;
                   #   datapoint_hashes(); ordered_indices(seed); segment_slices(m); val_tail(n_v)
  schedule.py      # cosine-with-warmup extracted from train.py:231 get_lr (keeps the iter+1 warmup fix)
  trainer.py       # segment loop, deterministic modes, DDP, transcript writing, resume-at-segment
  transcript.py    # on-disk transcript layout + manifest.json + integrity hashes + optimizer-state pruning
  metrics/
    losses.py      # batched no-grad per-datapoint loss over an index subset
    memorization.py# M, ΔM, memorization matrix, PBQ/FBQ/λ, App-B binomial data-order test
    weights.py     # ||W_i-W_{i-1}||₂ ; Eq.1 normalized reproduction error ; outlier statistics
  attacks/         # glue.py, interpolate.py, data_addition.py, data_subtraction.py, reorder.py, fake_init.py
  verify.py        # Appendix A steps 1-7 -> report.json (accept/reject + per-check evidence + cost accounting)
  report.py        # results/<tier>/<exp_id>/{metrics.csv,summary.json,manifest.json} + markdown table
  cli.py           # potd train | attack | measure | verify | report
configs/tiers/{test,reduced,paper}.yaml
configs/experiments/*.yaml
tests/{unit,smoke,claims}/
results/           # raw outputs (gitignored except manifests)
```

**Modularity contract.** Nothing in `metrics/`, `attacks/`, `verify.py`, or `seeds.py` may import
`potd/models/*`; they see only the `ModelAdapter` protocol (`potd/registry.py`) + a transcript
directory. `potd/trainer.py` reaches models only through `registry.build_model`. Adding Pythia later = one adapter in
`potd/models/hf_causal.py` + a `TranscriptSource` that reads EleutherAI's published checkpoints instead of
training. **Not implemented now**, only kept reachable.

### Key modelling decision: what a "datapoint" is

`d_j` := the non-overlapping token block `tokens[j·B : j·B + B + 1]` (`B = block_size`), so
`n = ⌊(len(tokens)−1)/B⌋`. `H(d_j) = sha256(raw uint16 bytes)`. Training consumes datapoints strictly in
the order `S = G_p(s)`; batches are consecutive slices of `S`; **segment `Π_i` = exactly the datapoints
consumed during steps `[(i−1)·T_seg, i·T_seg)`**; `D_v` = the **last `n_v` entries of `S`** (App A step 2),
never used for gradients. This makes "amount of data" literally countable, so addition/subtraction attacks
are exact, and `L(d,W)`, `M(d,W)`, `ΔM(d,i)` are all well defined.

### Configuration tiers

> Intent as approved. The tiers as built are `configs/tiers/{test,reduced,paper}.yaml`, which are
> the only source of truth for these numbers; the table restates them and can drift.

| | **test** | **reduced** (default "full" per phase) | **paper** (final only) |
|---|---|---|---|
| purpose | compile + logic, CI, laptop | trends comparable to figures | numeric comparison to figures |
| device | cpu / mps, `compile=False` | 1–4×A100/A40, DDP | 4×A40-equivalent, DDP |
| corpus | shakespeare (BPE), `block_size=64` | OpenWebText slice (~0.5B tok), `block_size=1024` | OpenWebText full, `block_size=1024` |
| model | 2L/2H/64d (~0.2M) | **GPT-2 124M exactly** (12L/12H/768d) | GPT-2 124M |
| tokens/step | 4·64 = 256 | 122,880 (`grad_accum` × world × 12 × 1024) | **491,520** |
| steps / segments | 40 steps / **m=4** | 4,500 steps / **m=18** (250/seg) | **18,000 / m=18** (1,000/seg) |
| LR | 6e-4, warmup = 11.1% of steps, cosine → `lr/10` | same shape | 6e-4, 2,000 warmup, cosine → 6e-5 |
| α (sampling) | 1.0 | 0.01 (crankable) | 0.01 |
| seeds | 1 | 4 (retrain) / 20 (λ) | 4 / 20 |
| wall clock | < 2 min | hours | days |

Invariants held across tiers: **m=18 segments** (except test), warmup as a *fraction* of steps, cosine
decaying exactly 10×, checkpoint at every segment boundary, `tokens_per_step` independent of world size.

**Assumption to flag:** Shakespeare-BPE has only ~294 datapoints of 1024 tokens — far too few for the
memorization statistics at m=18. It is therefore the **test tier only**; the `reduced` tier needs a real
mid-size corpus, so `data/openwebtext/prepare.py` gains a `max_tokens` knob (copy, not edit, → 
`data/openwebtext_slice/prepare.py`) producing a single `tokens.bin` plus two **disjoint reserve pools**
never in `D`: an OWT pool (for the +50% same-distribution addition attack) and a Pile-GitHub pool (for the
+5% different-distribution one).

---

## Phase 0 — Infrastructure and the honest reference run

*No defense yet. Everything later phases stand on. This is what gets built first, in this order.*

**0.1 Environment.** `python3 -m venv .venv`; `requirements.txt` pinned to `torch==2.13.0`, `numpy`,
`tiktoken`, `scipy`, `pyyaml`, `tqdm`, `pytest`, plus `datasets` marked as an extra needed only for OWT
prep. Add `.venv/`, `results/`, `transcripts/`, `*.bin` to `.gitignore`.
*Done when:* `.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"` works.

**0.2 Data substrate.** `data/shakespeare/prepare.py` (already present, tiktoken BPE) is run as-is for the
test tier. New `potd/data.py`:
- `DatapointIndex(tokens_path, block_size)` → `n`, `__getitem__(j) -> (x, y)` over the non-overlapping
  record `tokens[j·B : j·B+B+1]`, memmap-backed (reopened per batch, per the `train.py:118` leak note).
- `datapoint_hashes()` → `list[bytes]` of `sha256(raw uint16 bytes)`, cached to `hashes.npy`.
- `ordered_indices(seed)`, `segment_slices(m, n_v)`, `val_tail(n_v)`.
*Done when:* segments + `D_v` tile `[0,n)` exactly once, and a `block_size=64` Shakespeare index reports a
usable `n` (≈4.7k datapoints).

**0.3 Config + registry.** `potd/config.py` (frozen dataclasses `ModelSpec / DataSpec / TrainSpec /
ProtocolSpec / AttackSpec / ExperimentSpec`, YAML load with `extends:` tier inheritance, dotted CLI
overrides like `--train.max_steps=40`, and `to_dict()` for the manifest) and `potd/registry.py`.
`potd/models/nanogpt.py` wraps `model.py`'s `GPT`/`GPTConfig` behind a `ModelAdapter` protocol
(`build`, `state_dict`, `load_state_dict`, `flat_param_vector`, `per_datapoint_loss`, `configure_optimizers`
— the last delegating to `GPT.configure_optimizers:263`). `potd/schedule.py` lifts `get_lr` from
`train.py:231` verbatim, keeping the `(it+1)/(warmup_iters+1)` warmup fix from commit `dc81cb3`.
*Done when:* the three tier YAMLs load and round-trip, and an unknown key or wrong type raises a clear error
(unlike `configurator.py:42`'s `type(x)==type(y)` assert).

**0.4 §4.3 primitives.** `potd/seeds.py`: `H = sha256`;
`seed_from_dataset(hashes, s_rand) = H(H(d₁)∘…∘H(d_a)∘s_rand)`; `G_r(s)` → `W₀` (a
`torch.Generator` seeded from `s` driving `model.py:_init_weights:162`); `G_p(s)` → permutation
(Fisher–Yates over an independent stream derived from the same `s`).
*Done when:* `W₀` is bit-identical across two processes given the same `s`, and differs for `s_rand+1`.

**0.5 Transcript store.** `potd/transcript.py` — directory layout
`transcripts/<run_id>/{manifest.json, hashes.npy, ckpt_000/…ckpt_018/{model.pt, optim.pt, rng.pt}}`;
`manifest.json` records per checkpoint `{segment, iter, datapoint_range, tokens_seen, lr, train_loss,
val_loss, sha256(model.pt), wall_clock}` plus a header with the full `ExperimentSpec`, `s_rand`, `s`, and
`provenance` (`honest` / attack name + parents). `Transcript.load_weights(i)`, `.load_optim(i)`,
`.prune_optim(keep)` (writes what it dropped back into the manifest), `.verify_integrity()`.
*Done when:* round-trip equality and a deliberately corrupted `model.pt` fails `verify_integrity()`.

**0.6 Trainer.** `potd/trainer.py` — segment loop that consumes `S = G_p(s)` strictly in order, writes a
checkpoint at every segment boundary (including `ckpt_000 = W₀`), supports `--resume_segment=i`
(exact restart from `W_{i-1}` incl. optimizer + RNG), `determinism: strict|realistic`, grad-accum and DDP
carried over from `train.py:292-314` with `tokens_per_step` held invariant to world size.
*Done when:* two strict-mode test-tier runs are **bitwise identical**; realistic mode is not; resume at
segment `i` reproduces the original `W_i` bitwise in strict mode.

**0.7 Measurement + reporting.** `potd/metrics/losses.py` (batched no-grad per-datapoint loss over an
index subset, α-sampled with a fixed sampling seed so the same points are reused across all checkpoints —
App A step 4a's "consistent across all checkpoints"), `potd/metrics/weights.py`
(`‖W_i−W_{i−1}‖₂`, Eq. 1 error, robust-outlier stats), `potd/report.py` (writes
`results/<tier>/<exp_id>/{metrics.csv, summary.json, manifest.json}` and renders a markdown table),
`potd/cli.py` (`train | measure | attack | verify | prune | report`).
*Done when:* `potd measure weights --transcript …` emits a per-segment CSV for a test-tier run.

**Tests.** `tests/unit`: hash stability + avalanche (1-bit flip ⇒ permutation Hamming distance ≈ random);
`G_p` bijection/reproducibility; index coverage & disjointness; `get_lr(0) > 0` and `get_lr` monotone
after warmup; transcript round-trip/corruption; config override & error paths.
`tests/smoke`: `potd train` completes the test tier on **cpu** (strict) and **mps** (realistic); bitwise
determinism pair; resume-at-segment equality.

**End-of-phase full-scale action:** prepare the reduced-tier OWT slice (+ the two reserve pools), then
launch honest **run A** and honest **run B** (different `s_rand`) on the cloud node. Raw deliverable:
per-segment table of `iter, tokens, train_loss, val_loss, ‖W_i−W_{i−1}‖₂, wall_clock, $`, with a cost
estimate presented *before* launching.

⛔ **Gate 0** — I stop after the local test-tier suite is green and show you the numbers + cost estimate;
no GPU is rented without your say-so.

---

## Phase 1 — Defense §4.1: existing Proof-of-Learning tools

Implements the three cheap/expensive PoL checks: **validation-loss trajectory** outliers,
**segment weight-change** `‖W_i−W_{i−1}‖₂` outliers, and **segment retraining** with
Eq. 1 (ε,δ)-reproducibility:
`err_i = ‖Ŵ_i−W_i‖₂ / ((‖Ŵ_i−W_{i−1}‖₂ + ‖W_i−W_{i−1}‖₂)/2)`, `Ŵ_i = R(W_{i−1}, Π_i, c; M)`.
**ε calibration:** 4 honest retrains of the same segment under different hardware-noise seeds → the
honest `err` distribution → ε set above its max (paper's "calibrated against natural variance").

### 1a — Glue-ing attack ⛔ gate
`potd attack glue --a=runA --b=runB --glue_after=9 --b_start=10` builds
`(W₀^A,…,W₉^A, W₁₀^B,…,W₁₈^B)` while still claiming `D^A` — the paper's "switch after the 9th checkpoint,
`j ≫ 0`". Raw output: `‖W_i−W_{i−1}‖₂` and `val_loss` for all i on honest vs glued (expect a spike and a
jump at i=10), plus Eq. 1 error for the glued segment.
Claims: **C1** weight-change at the glue point is a >kσ outlier vs its neighbours; **C2** val-loss
discontinuity at the glue point; **C3** honest transcript triggers neither.

### 1b — Data addition attack ⛔ gate
For attacked segment `i ∈ {1, 10, 18}` and two addition types (**+50% OpenWebText**, **+5% Pile-GitHub**,
drawn from the reserve pools so the extra data is genuinely undisclosed), retrain segment i from `W_{i−1}^A`
on `Π_i ∪ Π'` and report the claimed `W_i^atk`. Extra data is interleaved into the segment's batch stream;
the number of optimizer steps grows proportionally (the prover really did more compute) — the alternative
(same step count, larger batches) is available as `addition_mode` and I'll report both at reduced tier.
Raw output per (segment, type): `‖W_i−W_{i−1}‖₂`, Eq. 1 error over 4 seeds (mean±sd), honest ε, and the
α=1% memorization scores (expected to show **nothing** — a negative control for phase 2).
Claims: **C4** addition produces a weight-change spike at the attacked segment; **C5** Eq. 1 error exceeds
ε for attacked segments and stays under it for honest ones; **C6** the memorization test does *not* detect
addition (paper: undisclosed `d' ∈ D'` are untestable).

---

## Phase 2 — Defense §4.2: memorization tests

`M(d,W) = E_{d'∈D_v}[L(d',W)] − L(d,W)`; `ΔM(d,i) = M(d,W_i) − M(d,W_{i−1})`.
Deliverable: the **memorization matrix** (rows = segments `Π_i` sampled at α, columns = checkpoints
`W_0…W_m`, optionally windowed to `±β`), the per-row `argmax_j` with a hit/miss flag (the paper's
red vs magenta boxes), plus App-F variants: **fraction above the 50th percentile** and **fraction below the
10th percentile** of the `D_v` `ΔM` distribution, and **ΔM histograms** (diagonal vs `D_v`).
α is a knob; default 0.01, with an App-F-style high-α run available at reduced tier only.

### 2a — Interpolation attack ⛔ gate
Train A to checkpoint 5, then fabricate `W_6…W_18 = a·W_j^B + (1−a)·W_5^A` with `a` linearly spaced so the
last equals `W_j^B` (`a_schedule` configurable). Raw output: val-loss curve honest vs interpolated (paper:
"perfectly overlaps"), `‖W_i−W_{i−1}‖₂` (smooth — the attack's whole point), and the memorization matrix
with argmax flags at α=0.01.
Claims: **C7** §4.1 checks *pass* on the interpolated transcript (attack defeats PoL tools);
**C8** every interpolated checkpoint fails the memorization argmax test while honest checkpoints pass.

### 2b — Glue-ing under the memorization test ⛔ gate
Reuse phase-1's glued transcript (free). Raw output: memorization matrix showing the diagonal pattern
**cut off abruptly** at the glue point; per-segment argmax flags before/after.
Claim: **C9** for `i > glue`, memorization of `Π_{i−1}, Π_{i−2}, …` collapses to the `D_v` baseline.

---

## Phase 3 — Defense §4.2: λ upper bound on data subtraction

`PBQ(d,p,W_i) = 𝟙(E_{d'∈D_v}𝟙(ΔM(d',W_i) > ΔM(d,W_i)) ≤ p)`,
`FBQ(Π,p,W_i) = E_{d∈Π}[PBQ]`, `λ = FBQ(Π_i,p,W_i)/FBQ(D_v,p,W_i) ≥ κ`.
Parameters from App G.3: **p ∈ {0.1, 0.2}**, **α = 0.01**, **20 random seeds**.

### 3 — Data subtraction attack ⛔ gate
κ ∈ **{0%, 5%, 50%, 95%}** on a chosen segment: the prover trains segment i on only `(1−κ)·k` datapoints
while claiming all `k`. **Ambiguity in the paper** → `subtraction_mode` flag, both reported at reduced tier:
`resample_retained` (default: same step count and batch size, drawn only from the retained subset, so
compute and weight-change are unchanged and only the memorization signal moves) vs `fewer_steps`
(proportionally fewer steps). Raw output: `λ(p, κ, seed)` table (mean±sd over 20 seeds), the two `FBQ`
terms separately, and `ΔM` histograms for the retained vs dropped vs `D_v` populations.
Claims: **C10** λ ≈ 0 (tight upper bound) at κ=0; **C11** λ rises with κ and provides no bound at
κ ∈ {5,50,95}%; **C12** at κ=50% the `ΔM` distribution over the claimed `Π_i` is bimodal and λ tracks the
left mode's mass.

---

## Phase 4 — Defense §4.3: fixed initialization and data order

The machinery is built in phase 0; this phase *tests* it and adds the Appendix-B statistical test:
`z = median_{d∈D} ΔM(d,W_i)`; `t(Π?) = Σ_{j=1..n_t} 𝟙(ΔM(d_j,W_i) > z)`; one-sided binomial p-value at
`c = 0.5`.

### 4a — Data-order / substitution attack ⛔ gate
Prover keeps the true weights but claims a different `Π?`: (i) a globally random permutation, (ii) segments
cyclically shifted, (iii) one datapoint's bytes altered (so `s` and hence the whole order change). Raw
output: `t/n_t` and binomial p-value for the true `Π_i` vs each fake, across all i and several `n_t`.
Claims: **C13** true `Π_i` gives `t/n_t > 0.5` with a small p-value; **C14** fake orderings give p-values
consistent with `Binom(n_t, 0.5)`; **C15** a 1-bit dataset change makes the recomputed order essentially
unrelated (avalanche), so `D` is pinned.

### 4b — Initialization spoofing ⛔ gate
Claim a `W₀ ≠ G_r(s)` (perturbed, or another run's init). Cheap. Claim **C16**: verifier rejects at App-A
step 3; App-D's hardness argument is cited, not re-derived.

---

## Phase 5 — Appendix A: the combined protocol

`potd verify --transcript=… --alpha=0.01 --p=0.1 --sigma=… --epsilon=…` implements the full protocol:
1. `W_m = W*`; 2. recompute `s` from `D`/hashes → `Π`, `D_v`; 3. `W₀ = G_r(s)`; 4. per segment build the
suspicious list `Q` from (4a) memorization sampling, (4b) the App-B ordering test, (4c) the λ subtraction
bound, (4d) val-loss continuity, (4e) weight-displacement outliers; 5. add σ random segments to `Q`;
6. retrain each `i ∈ Q` and test Eq. 1 against ε; 7. accept/reject.
Output `report.json`: per-check evidence, `Q`, the verdict, and the **A.1 cost accounting** — hashes
counted, inferences `4αn`, gradient steps `n·|Q|/m`, expressed as a % of the prover's training compute
(paper: ≈1.3% at α=0.01).
Claims: **C17** honest transcript accepted; **C18–C21** each attacked transcript rejected, and the *reason*
recorded matches the paper's attribution (glue→4d/4e, interpolation→4a, addition→step 6, subtraction→4c,
reorder→4b, fake init→step 3); **C22** measured verifier cost within the paper's order of magnitude.

⛔ **Gate 5** — then, only on your approval, the single **paper-exact** end-to-end run (full OpenWebText,
18,000 steps @ 491,520 tokens, runs A and B, all attacks) with a cost estimate beforehand.

---

## Verification / how to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once, Python 3.14 + torch 2.13
python data/shakespeare/prepare.py                                   # test-tier corpus

# fast, laptop, every phase (this is the CI suite)
.venv/bin/pytest tests/unit tests/smoke -q         # < 2 min, cpu

# test-tier end-to-end of everything built so far
.venv/bin/python -m potd.cli train  --config configs/tiers/test.yaml --run=A
.venv/bin/python -m potd.cli attack glue --config configs/experiments/glue.yaml --tier=test
.venv/bin/python -m potd.cli verify --transcript transcripts/test/glue --tier=test  # expect REJECT (4d/4e)

# end of a phase, on the cloud node
torchrun --standalone --nproc_per_node=4 -m potd.cli train --config configs/tiers/reduced.yaml --run=A
pytest tests/claims -q -m full --tier=reduced       # the C-numbered paper claims
python -m potd.cli report --tier=reduced --phase=1  # markdown table of raw numbers -> shown to you

# paper-style figures over whatever results exist -- no training, seconds to re-render
.venv/bin/python -m potd.cli figures --tier test
.venv/bin/python -m potd.cli figures --results-dir results/test/phase2-memorization
```

- `tests/unit` — pure logic, no training: hashing/avalanche, permutation, `FBQ`/`λ` against closed-form
  synthetic `ΔM` arrays, binomial p-values against `scipy.stats.binomtest`, Eq. 1 algebra, transcript IO.
- `tests/smoke` — test-tier end-to-end per attack: honest ⇒ ACCEPT, attacked ⇒ REJECT with the right reason.
- `tests/claims` — one test per **C-number** above, `@pytest.mark.full`, parameterized by tier; asserts the
  *qualitative direction* the paper claims (e.g. `λ(κ=0) < λ(κ=5%) < λ(κ=50%)`), never a hard-coded figure
  value. Raw numbers always land in `results/<tier>/<exp>/metrics.csv` for your own comparison.

## Open assumptions I'll flag in code comments and in each phase report

1. `n_v` (validation-set size) is unspecified in the paper → default `n_v = k` (one segment's worth).
2. App F says GPT-2 memorization plots used "100% data"; at paper scale that exceeds training cost, so α
   stays a knob (default 0.01, the value used for the attack figures).
3. The data-subtraction prover's step-count convention is unspecified → both modes reported (§Phase 3).
4. The data-addition prover's batching convention is unspecified → both modes reported (§Phase 1b).
5. Glue-ing `j` ("`j ≫ 0`") is set to `glue_after + 1` so the transcript keeps m=18 segments.
