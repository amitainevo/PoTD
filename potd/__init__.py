"""Proof-of-Training-Data (arXiv:2307.00682) experiments on top of nanoGPT.

Package layout mirrors the paper:

    paths.py              --            every directory and on-disk filename, and the rule
                                        for where new corpora, pools and configs go
    constants.py          --            thresholds, protocol defaults, run labels
    spec.py               Section 3     M: the typed configuration a transcript declares
    seeds.py              Section 4.3   certified-random init and data order
    datapoints.py         Section 3     D as an ordered sequence of hashable datapoints
    trainer.py            Section 3     the training operator R(W_{i-1}, Pi_i, c; M)
    transcript.py         Section 3     the witness W on disk
    metrics/weights.py    Section 4.1   ||W_i - W_{i-1}|| and Eq. 1 reproducibility
    metrics/memorization  Section 4.2   M, Delta-M, PBQ/FBQ/lambda, App. B ordering test
    attacks/              Section 6     glue-ing, interpolation, addition, subtraction
    verify.py             Appendix A    the combined verification protocol (phase 5)
    cost.py               Appendix A.1  the Verifier's compute, measured as a % of training
"""

from __future__ import annotations

import os

# Must be set before CUDA is initialized for torch.use_deterministic_algorithms(True) to
# work with cuBLAS GEMMs; harmless on CPU/MPS. Kept here because this package is imported
# before torch in every entry point.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

__all__ = ["paths", "constants", "spec", "datapoints", "seeds", "schedule", "registry",
           "trainer", "transcript", "report"]
