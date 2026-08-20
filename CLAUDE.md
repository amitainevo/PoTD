# PoTD — reproduction of arXiv:2307.00682 (Choi, Shavit & Duvenaud)

## Read before you work

`docs/PROGRESS.md` — the START HERE block at the top is the entry point: live status, results,
caveats, open tasks. It outranks `docs/PLAN.md`, which states approved intent and never as-built.
Paper notes are split per phase under `docs/paper/`; `00-index.md` says which two or three files
the current phase needs. Load only those.

## whiteboard.md — cross-session locks

Gitignored, at the repo root, injected into context at session start with your lock id. It is a
lock table and scratch, not a record; durable facts belong in `docs/PROGRESS.md`.

- **Claim the files you are about to edit** in its LOCKS table, then delete your row when done.
- Editing a path another session holds is **blocked by a hook** (`.claude/hooks/wb-lock.py`).
  When blocked: pick another scope or add a BLOCKED line — never work around the lock.
- Re-read the board before writing to it; another session may have changed it under you.
- `/wb-init` (user-invoked only) resets the board to rules + empty sections, and creates it
  on a fresh clone. The rules themselves live in `.claude/whiteboard-template.md`.

## Non-negotiables (stated in full in docs/PROGRESS.md — never drop them)

1. **Approval gate after every attack.** Stop and report; do not roll on to the next phase.
2. **No unapproved improvements on the paper's method** — this is a reproduction. Where the paper
   is silent, implement the branches and report the ambiguity (`docs/PLAN.md` amendments, §5b).
3. **A check may never read `transcript.provenance`.** `potd/checks.py` and `potd/verify.py` are
   forbidden it; only `potd/evaluation.py` and tests may, being the harness and not a Verifier.
4. Every attack/defense pairing reports **false negatives and false positives** both.
5. Numbers come from our own runs. **Never extract figures or values from the article.**

## Facts with one home — do not restate them elsewhere

| Fact | Lives in |
|---|---|
| where a new corpus / config / pool goes | `potd/paths.py` (module docstring) |
| thresholds, margins, run labels | `potd/constants.py` |
| what exists in the codebase | `docs/PROGRESS.md` §2 |
| tier parameters | `configs/tiers/*.yaml` |
| test counts and timings | `docs/PROGRESS.md` §1 |
| results, caveats, ambiguities, tasks | `docs/PROGRESS.md` §4–§7 |

## Naming that is easy to get wrong

`configs/` holds YAML you edit; `potd/spec.py` declares which keys are legal.
`data/<corpus>/` holds token bytes; `potd/datapoints.py` turns them into D.
Never reintroduce a `potd/config.py` or `potd/data.py` — the collision with those directories is
what the rename removed. No literal path, filename, threshold or run label anywhere but
`potd/paths.py` and `potd/constants.py`.

## Environment

`.venv/bin/python` (3.14, torch 2.13, macOS-arm64/MPS). Tests: `.venv/bin/python -m pytest tests -q`.
`results/` and `transcripts/` are gitignored — never assume another session's artifacts are present.
