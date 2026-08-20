# Paper notes index — arXiv:2307.00682

**Paper:** Dami Choi, Yonadav Shavit, David Duvenaud, *Tools for Verifying Neural Models' Training
Data* (arXiv:2307.00682). Full text: https://arxiv.org/abs/2307.00682 ·
https://ar5iv.labs.arxiv.org/html/2307.00682

**What these files are.** Condensed working notes: the definitions, equations, parameter values and
experimental settings this reproduction depends on, in my own words, with the paper's notation
preserved. They are *not* a reproduction of the paper — for the authoritative text, prose,
motivation, related work and figures, read the arXiv version. Anything marked
**[unspecified]** is a gap in the paper that this project had to fill; the choice made is recorded
in `docs/PROGRESS.md` §6.

**Why they are split.** So a session working on one phase can load only the two or three files that
phase needs, instead of carrying the whole paper.

## Files

| File | Paper sections | Contents |
|---|---|---|
| `01-problem-and-threat-model.md` | §3 | transcript `T = {D, M, 𝒲}`, segments, `R(·)`, Prover/Verifier game, uniqueness & faithfulness, threat model |
| `02-pol-tools.md` | §4.1 | validation-loss trajectories, weight-change checks, segment retraining, **Eq. 1** (ε,δ)-reproducibility |
| `03-memorization.md` | §4.2 (first half) | `M(d,W)`, `ΔM(d,i)`, the diagonal/peak claim, forgetting |
| `04-subtraction-lambda.md` | §4.2 (second half) | `PBQ`, `FBQ`, the **λ** upper bound on subtracted fraction κ |
| `05-init-and-data-order.md` | §4.3, App. B | `s(D,s_rand)`, `G_r`, `G_p`, uniqueness argument, the binomial data-order test |
| `06-combined-protocol.md` | §4.4, App. A, A.1 | the seven protocol steps, the list `Q`, cost accounting (~1.3%) |
| `07-experimental-setup.md` | §5, App. E | GPT-2 124M / OpenWebText config, LR schedule, hardware, Pythia setup |
| `08-attacks.md` | §6 | glue-ing, interpolation, data addition, data subtraction — constructions and reported outcomes |
| `09-appendix-plots.md` | App. F, G | the four memorization plot types, per-attack plot configurations |

## Which files each phase needs

| Phase | Defense / task | Read |
|---|---|---|
| 0 | infrastructure, transcripts, trainer | `01`, `07` |
| 1a | §4.1 vs glue-ing | `02`, `08`, `07` |
| 1b | §4.1 vs data addition | `02`, `08` |
| 2a | §4.2 memorization vs interpolation | `03`, `08`, `09` |
| 2b | §4.2 vs glue-ing (re-test) | `03`, `08` |
| **3** | **§4.2 λ vs data subtraction** | **`04`, `08`, `09`** |
| 4a | §4.3 data order vs reorder | `05` |
| 4b | §4.3 init vs init spoofing | `05` (App. D is a hardness argument — cite, don't re-derive) |
| 5 | Appendix A combined protocol | `06`, plus whichever checks are being assembled |
| — | any full-scale run | `07` |

## Sections deliberately not transcribed

- **§1 Introduction, §2 Related Work, §7 Discussion and Limitations, App. H Broader Impacts** —
  motivation and context; nothing this reproduction computes depends on them.
- **App. C Verifier Objectives** — a table of what different verifiers might want to establish;
  orthogonal to the experiments.
- **App. D Hardness of Spoofing a Weight Initialization** — a hardness argument. Phase 4b cites it;
  it is not re-derived or re-tested here.
