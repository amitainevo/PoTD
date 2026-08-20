# PoTD — reproducing *Tools for Verifying Neural Models' Training Data*

An incremental reproduction of the GPT-2 experiments in
[**Proof-of-Training-Data**, Choi, Shavit & Duvenaud, arXiv:2307.00682](https://arxiv.org/abs/2307.00682).

A Prover publishes a training transcript `T = {D, M, 𝒲}` — dataset, hyperparameters, and a
sequence of weight checkpoints `W₀ … W_m = W*`. A Verifier, spending roughly 1.3% of the
original training compute, decides whether that data really produced those weights. The paper
gives three families of defenses, composes them into a combined protocol (its Appendix A), and
tests them against four attacks. This repo builds that up one defense and one attack at a time.

| Paper | Here |
|---|---|
| §4.1 Proof-of-Learning tools | `potd/metrics/weights.py` |
| §4.2 memorization tests | `potd/metrics/memorization.py` |
| §4.3 certified init + data order | `potd/seeds.py` |
| §3 training operator `R(W_{i-1}, Π_i, c; M)` | `potd/trainer.py` |
| §3 witness `𝒲` | `potd/transcript.py` |
| §6 attacks | `potd/attacks/` |
| Appendix A combined protocol | `potd/verify.py` *(not built yet — phase 5)* |

## Relationship to nanoGPT

The starting point was [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (MIT), and the
GPT-2 network is still nanoGPT's, vendored into `potd/models/nanogpt.py`. The rest of nanoGPT
was removed rather than kept alongside, because the protocol needs different behavior in
exactly the places nanoGPT had its own:

- **`train.py` → `potd/trainer.py`.** nanoGPT samples random offsets into a token stream and
  overwrites a single `ckpt.pt`. The protocol needs data consumed in a *committed order*
  `S = G_p(s)`, every segment boundary checkpointed and kept, and any single segment
  re-executable from `W_{i-1}`.
- **`configurator.py` → `potd/spec.py`.** Typed, nested, YAML-with-inheritance config;
  unknown keys are errors and `int → float` widening is allowed.
- **`model.py` → `potd/models/nanogpt.py`.** Same network, plus seeded initialization
  (`W₀ = G_r(s)`) and per-datapoint loss. `from_pretrained`, `generate` and `crop_block_size`
  are gone: a transcript must start from `G_r(s)`, never from published weights.
- **`sample.py`, `bench.py`, `config/`, the notebooks, `data/shakespeare_char/`** — unreachable
  from the protocol, so removed.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/shakespeare/prepare.py        # test-tier corpus
```

Verified on Python 3.14 / macOS-arm64 with torch 2.13 (MPS). `datasets` is an extra, needed
only to prepare OpenWebText for the larger tiers.

## Configuration tiers

Everything is config-driven; `configs/tiers/` holds three scales that share every structural
parameter and differ only in compute. Those YAML files are the source of truth; the table below
restates them.

| | `test` | `reduced` | `paper` |
|---|---|---|---|
| corpus | Shakespeare BPE | OpenWebText slice | OpenWebText |
| model | 2L/2H/64d | GPT-2 124M | GPT-2 124M |
| tokens/step | 256 | 122,880 | 491,520 |
| steps (segments) | 40 (m=4) | 4,500 (m=18) | 18,000 (m=18) |
| determinism | strict (bitwise) | realistic | realistic |
| runs in | seconds, laptop CPU | hours, 1–4 GPUs | days, 4×A40-class |

`test` exists so every code path is exercised cheaply and bitwise-reproducibly; `paper`
mirrors Section 5 and Appendix E exactly.

## Usage

```bash
P=.venv/bin/python
$P -m potd.cli config --config configs/tiers/test.yaml          # resolved config
$P -m potd.cli data   --config configs/tiers/test.yaml          # commit to D, derive s
$P -m potd.cli train  --config configs/tiers/test.yaml          # honest transcript
$P -m potd.cli check    --transcript transcripts/test/A         # integrity hashes
$P -m potd.cli measure  --transcript transcripts/test/A         # ||W_i - W_{i-1}||
$P -m pytest tests -q                                           # the test suite
```

Override any parameter without editing YAML:

```bash
$P -m potd.cli train --config configs/tiers/test.yaml --set train.device=mps \
                     --set train.determinism=realistic --set protocol.num_segments=6
```

Multi-GPU (the `tokens_per_step` a spec declares is world-size invariant):

```bash
torchrun --standalone --nproc_per_node=4 -m potd.cli train --config configs/tiers/reduced.yaml
```

## Results

Raw per-checkpoint and per-segment numbers land in `results/<tier>/<experiment>/`, printed as
markdown tables. Comparison against the paper's figures is deliberately left to the reader —
nothing here is extracted from the article's plots.

Every attack/defense pairing reports a full confusion matrix (`confusion.csv`,
`confusion_aggregate.csv`, `union_detection.csv`): **false negatives and false positives both**,
since a check that flags everything "detects" every attack while being worthless — and under
Appendix A each flagged segment is paid for in gradient compute.

**See [`docs/PROGRESS.md`](docs/PROGRESS.md)** for phase status, results so far, caveats, open
paper ambiguities, and the task list.

## License

MIT, inherited from nanoGPT. See `LICENSE`.
