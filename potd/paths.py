"""Every directory and on-disk filename this project reads or writes.

The repository has a deliberate split that is easy to mistake for duplication:

    configs/            the YAML you edit          <->  potd/spec.py declares what keys are legal
    data/<corpus>/      the token bytes on disk    <->  potd/datapoints.py turns them into D
    transcripts/        what a training run emits  <->  potd/transcript.py reads and writes them
    results/            what an experiment emits   <->  potd/report.py writes them

**Where new things go.**

    a new corpus            data/<name>/prepare.py, writing DEFAULT_TOKENS_FILE next to it;
                            `data.name: <name>` in a config then resolves to it
    a new reserve pool      data/pools/, referenced by `data.pools` -- never a corpus of its own,
                            because pools must never be addressable as part of D
    a new experiment        configs/experiments/<name>.yaml
    a new compute scale     configs/tiers/<name>.yaml, via `extends:`
    anything a run produces transcripts/ or results/ -- both gitignored, both regenerable

No module outside this one may hardcode any of these names; import them from here so a layout
change is one edit and `grep` over this file answers "where does X live".
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- source-controlled inputs ---------------------------------------------------------
DATA_DIR = REPO_ROOT / "data"
POOLS_DIR = DATA_DIR / "pools"
CONFIGS_DIR = REPO_ROOT / "configs"
TIERS_DIR = CONFIGS_DIR / "tiers"
EXPERIMENTS_DIR = CONFIGS_DIR / "experiments"

# --- generated, gitignored, regenerable -----------------------------------------------
TRANSCRIPTS_ROOT = REPO_ROOT / "transcripts"
RESULTS_ROOT = REPO_ROOT / "results"
FIGURES_DIRNAME = "figures"

# --- filenames inside a corpus directory ----------------------------------------------
DEFAULT_TOKENS_FILE = "train.bin"

# --- filenames inside a transcript directory ------------------------------------------
MANIFEST_FILE = "manifest.json"
MODEL_FILE = "model.pt"
OPTIM_FILE = "optim.pt"
RNG_FILE = "rng.pt"
ORDER_FILE = "order.npy"

# --- filenames inside a results directory ---------------------------------------------
SUMMARY_FILE = "summary.json"

# --- the on-disk transcript schema ----------------------------------------------------
CHECKPOINTS_KEY = "checkpoints"   # the manifest key listing every checkpoint record
TRANSCRIPT_FORMAT = "potd-transcript/1"


def corpus_dir(name: str) -> Path:
    """The directory holding the corpus a config's `data.name` selects."""
    return DATA_DIR / name


def tier_config(name: str) -> Path:
    """configs/tiers/<name>.yaml -- a compute scale."""
    return TIERS_DIR / f"{name}.yaml"


def experiment_config(name: str) -> Path:
    """configs/experiments/<name>.yaml -- one phase's attack/defense run."""
    return EXPERIMENTS_DIR / f"{name}.yaml"
