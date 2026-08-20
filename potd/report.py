"""Raw-results output: CSV + JSON on disk, markdown table for reading.

The point of this project is comparison against the paper's figures, done by a human. So
every experiment writes its *raw* per-checkpoint / per-segment numbers and never a
figure-derived summary.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

from . import paths

RESULTS_ROOT = paths.RESULTS_ROOT


def result_dir(tier: str, experiment: str, *, create: bool = True) -> Path:
    d = RESULTS_ROOT / tier / experiment
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def write_rows(path: str | Path, rows: Sequence[dict]) -> Path:
    """Write a list of dicts as CSV, unioning keys in first-seen order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def read_rows(path: str | Path) -> list[dict]:
    """Read a CSV written by `write_rows` back into dicts, restoring numbers and booleans.

    The inverse of `write_rows`, and the only reader `potd figures` needs: a figure is rendered
    from the same raw table the experiment wrote, never from a re-run of the experiment.

    Coercion is deliberately narrow. Anything that does not parse as a bool, int or float stays a
    string, so identifiers that merely look numeric (a `segment` of "10", a config label) are still
    usable, while genuinely empty cells become None rather than "".
    """
    path = Path(path)
    with open(path, newline="") as fh:
        return [{k: _coerce(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _coerce(value: str | None) -> Any:
    if value is None or value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)  # also handles "nan" and "inf", which _fmt round-trips
    except ValueError:
        return value


def read_json(path: str | Path) -> Any:
    path = Path(path)
    return json.loads(path.read_text())


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.3e}"
        return f"{v:.4f}".rstrip("0").rstrip(".") or "0"
    return str(v)


def markdown_table(rows: Sequence[dict], columns: Sequence[str] | None = None) -> str:
    if not rows:
        return "_(no rows)_"
    cols: list[str] = list(columns) if columns else []
    if not cols:
        for row in rows:
            for k in row:
                if k not in cols:
                    cols.append(k)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def emit(
    tier: str,
    experiment: str,
    rows: Sequence[dict],
    *,
    summary: dict | None = None,
    columns: Sequence[str] | None = None,
    print_table: bool = True,
) -> Path:
    """Write metrics.csv (+ summary.json) and optionally print the markdown table."""
    d = result_dir(tier, experiment)
    write_rows(d / "metrics.csv", rows)
    if summary is not None:
        write_json(d / paths.SUMMARY_FILE, summary)
    if print_table:
        print(markdown_table(rows, columns))
        print(f"\nraw results: {d}")
    return d
