"""One module per (defense, attack) pair, so every raw table in the write-up is reproducible.

Each `run(spec, ...)` builds whatever transcripts it needs, applies the Verifier's checks, and
returns named tables of raw numbers. Comparison against the paper's figures is left to the reader.
"""
