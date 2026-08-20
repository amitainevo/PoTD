"""Undisclosed reserve pools for the data-addition attack, at test scale.

Section 6 adds, to a single segment, either "50% additional data from the same distribution
(OpenWebText)" or "5% additional data from different distribution (Github)". The essential
property is that the extra datapoints are *not in D*: the Verifier cannot evaluate a loss on
data it does not know exists, which is exactly why the memorization test cannot see this attack.

At test scale, offline stand-ins with the right character:

  same_dist  -- data/shakespeare/val.bin, already written by that dataset's prepare.py. Same
                corpus and tokenizer as D, disjoint from it.
  other_dist -- this repository's own Python source, BPE-encoded. Genuinely a different
                distribution (source code rather than prose), genuinely offline.

At the reduced and paper tiers `data.pools` points instead at a held-out OpenWebText slice and
at the Pile's Github component; nothing else changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tiktoken

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent


def collect_python_sources() -> str:
    """Every .py file in the project, concatenated in a deterministic order."""
    parts: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        if any(seg in {".venv", "__pycache__", "transcripts", "results"} for seg in path.parts):
            continue
        parts.append(f"# file: {path.relative_to(REPO_ROOT)}\n{path.read_text()}\n")
    return "\n".join(parts)


def write_tokens(text: str, out: Path) -> int:
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(text)
    np.array(ids, dtype=np.uint16).tofile(out)
    return len(ids)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    same = REPO_ROOT / "data" / "shakespeare" / "val.bin"
    if not same.exists():
        print(f"error: {same} missing -- run data/shakespeare/prepare.py first", file=sys.stderr)
        return 1
    n_same = same.stat().st_size // 2
    print(f"same_dist  : {same.relative_to(REPO_ROOT)} ({n_same:,} tokens, reused as-is)")

    code = collect_python_sources()
    out = OUT_DIR / "code.bin"
    n_code = write_tokens(code, out)
    print(f"other_dist : {out.relative_to(REPO_ROOT)} ({n_code:,} tokens "
          f"from {len(code):,} chars of Python)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
