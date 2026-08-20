"""On-disk training transcript T = {D, M, W} (paper Section 3).

nanoGPT keeps one `out_dir/ckpt.pt` and overwrites it (train.py:286). The protocol needs the
whole witness W = (W_0, W_1, ..., W_{m-1}, W*) retained and aligned to segment boundaries, so
that the Verifier can (a) measure ||W_i - W_{i-1}||, (b) evaluate memorization at every
checkpoint, and (c) re-execute R(W_{i-1}, Pi_i, c; M) from any W_{i-1}.

Layout:

    <root>/
      manifest.json                # spec, seed, provenance, per-checkpoint metrics + hashes
      hashes.npy                   # cached H(d_j) (optional)
      ckpt_000/{model.pt,optim.pt,rng.pt}
      ...
      ckpt_018/{model.pt,optim.pt,rng.pt}

`optim.pt` is what makes a segment re-executable (Adam moments at W_{i-1}); it roughly
triples on-disk size, so `prune_optim` drops it for checkpoints no longer needed and records
in the manifest exactly what it dropped -- a pruned transcript must not silently look
verifiable when it is not.

This module knows nothing about models: the flattening order for weight-space metrics comes
from `param_order` in the manifest, written once by whoever built the transcript.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .paths import (  # the on-disk vocabulary, defined once in potd/paths.py
    CHECKPOINTS_KEY,
    MANIFEST_FILE,
    MODEL_FILE,
    OPTIM_FILE,
    RNG_FILE,
    TRANSCRIPT_FORMAT as FORMAT,
)


def sha256_file(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class CheckpointRecord:
    """One entry of the witness W."""

    index: int  # 0..m ; 0 is W_0, i is the checkpoint that closes segment i
    step: int
    segment: int | None  # the segment this checkpoint *closes*; None for W_0
    files: dict[str, str]  # filename -> sha256
    metrics: dict[str, Any]
    source: str = "trained"  # provenance of this specific checkpoint

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "step": self.step,
            "segment": self.segment,
            "files": self.files,
            "metrics": self.metrics,
            "source": self.source,
        }

    @staticmethod
    def from_dict(d: dict) -> "CheckpointRecord":
        return CheckpointRecord(
            index=d["index"], step=d["step"], segment=d["segment"],
            files=d["files"], metrics=d["metrics"], source=d.get("source", "trained"),
        )


class Transcript:
    def __init__(self, root: Path, manifest: dict):
        self.root = Path(root)
        self.manifest = manifest

    # -- construction -----------------------------------------------------------------
    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        spec_dict: dict,
        summary: dict,
        seed_info: dict,
        data_info: dict,
        param_order: list[str],
        provenance: dict,
        exist_ok: bool = False,
    ) -> "Transcript":
        root = Path(root)
        if root.exists():
            if not exist_ok:
                raise FileExistsError(f"transcript {root} already exists (pass --overwrite to replace)")
            shutil.rmtree(root)
        root.mkdir(parents=True)
        manifest = {
            "format": FORMAT,
            "spec": spec_dict,
            "summary": summary,
            "seed": seed_info,
            "data": data_info,
            "param_order": param_order,
            "provenance": provenance,
            CHECKPOINTS_KEY: [],
            "pruned_optimizer_states": [],
        }
        t = cls(root, manifest)
        t.save_manifest()
        return t

    @classmethod
    def load(cls, root: str | Path) -> "Transcript":
        root = Path(root)
        path = root / MANIFEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"no {MANIFEST_FILE} in {root}")
        manifest = json.loads(path.read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported transcript format {manifest.get('format')!r}")
        return cls(root, manifest)

    def save_manifest(self) -> None:
        (self.root / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=2))

    # -- accessors --------------------------------------------------------------------
    @property
    def records(self) -> list[CheckpointRecord]:
        return [CheckpointRecord.from_dict(d) for d in self.manifest[CHECKPOINTS_KEY]]

    @property
    def num_checkpoints(self) -> int:
        return len(self.manifest[CHECKPOINTS_KEY])

    @property
    def num_segments(self) -> int:
        return max(0, self.num_checkpoints - 1)

    @property
    def param_order(self) -> list[str]:
        return list(self.manifest["param_order"])

    @property
    def provenance(self) -> dict:
        return dict(self.manifest.get("provenance", {}))

    def ckpt_dir(self, i: int) -> Path:
        return self.root / f"ckpt_{i:03d}"

    def record(self, i: int) -> CheckpointRecord:
        for r in self.records:
            if r.index == i:
                return r
        raise KeyError(f"checkpoint {i} not in transcript {self.root}")

    def metrics_table(self) -> list[dict]:
        rows = []
        for r in sorted(self.records, key=lambda r: r.index):
            row = {"checkpoint": r.index, "step": r.step, "segment": r.segment, "source": r.source}
            row.update(r.metrics)
            rows.append(row)
        return rows

    # -- writing ----------------------------------------------------------------------
    def add_checkpoint(
        self,
        index: int,
        *,
        step: int,
        segment: int | None,
        model_state: dict,
        optim_state: dict | None = None,
        rng_state: dict | None = None,
        metrics: dict | None = None,
        source: str = "trained",
    ) -> CheckpointRecord:
        d = self.ckpt_dir(index)
        d.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        torch.save({k: v.detach().cpu() if torch.is_tensor(v) else v
                    for k, v in model_state.items()}, d / MODEL_FILE)
        files[MODEL_FILE] = sha256_file(d / MODEL_FILE)
        if optim_state is not None:
            torch.save(optim_state, d / OPTIM_FILE)
            files[OPTIM_FILE] = sha256_file(d / OPTIM_FILE)
        if rng_state is not None:
            torch.save(rng_state, d / RNG_FILE)
            files[RNG_FILE] = sha256_file(d / RNG_FILE)
        rec = CheckpointRecord(index=index, step=step, segment=segment, files=files,
                               metrics=dict(metrics or {}), source=source)
        self.manifest[CHECKPOINTS_KEY] = [
            c for c in self.manifest[CHECKPOINTS_KEY] if c["index"] != index
        ] + [rec.to_dict()]
        self.manifest[CHECKPOINTS_KEY].sort(key=lambda c: c["index"])
        self.save_manifest()
        return rec

    def copy_checkpoint_from(
        self, other: "Transcript", src_index: int, dst_index: int, *,
        step: int | None = None, segment: int | None = None,
        metrics: dict | None = None, source: str | None = None,
        include_optim: bool = True,
    ) -> CheckpointRecord:
        """Used by the glue-ing attack: splice another run's checkpoint into this witness."""
        src = other.record(src_index)
        d = self.ckpt_dir(dst_index)
        d.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        for name in (MODEL_FILE, OPTIM_FILE, RNG_FILE):
            if name not in src.files:
                continue
            if name == OPTIM_FILE and not include_optim:
                continue
            shutil.copy2(other.ckpt_dir(src_index) / name, d / name)
            files[name] = sha256_file(d / name)
        rec = CheckpointRecord(
            index=dst_index,
            step=step if step is not None else src.step,
            segment=segment if segment is not None else src.segment,
            files=files,
            metrics=dict(metrics if metrics is not None else src.metrics),
            source=source or f"{other.root.name}:ckpt_{src_index:03d}",
        )
        self.manifest[CHECKPOINTS_KEY] = [
            c for c in self.manifest[CHECKPOINTS_KEY] if c["index"] != dst_index
        ] + [rec.to_dict()]
        self.manifest[CHECKPOINTS_KEY].sort(key=lambda c: c["index"])
        self.save_manifest()
        return rec

    def save_array(self, name: str, arr: np.ndarray) -> None:
        np.save(self.root / name, arr)

    def load_array(self, name: str) -> np.ndarray:
        return np.load(self.root / name)

    # -- reading ----------------------------------------------------------------------
    def load_model_state(self, i: int) -> dict:
        # Transcript payloads are plain tensors/containers, so weights_only=True is safe
        # (and is torch>=2.6's default anyway).
        return torch.load(self.ckpt_dir(i) / MODEL_FILE, map_location="cpu", weights_only=True)

    def load_optim_state(self, i: int) -> dict:
        path = self.ckpt_dir(i) / OPTIM_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"optimizer state for checkpoint {i} is absent (pruned?); "
                f"segment {i + 1} cannot be re-executed from this transcript"
            )
        return torch.load(path, map_location="cpu", weights_only=True)

    def has_optim_state(self, i: int) -> bool:
        return (self.ckpt_dir(i) / OPTIM_FILE).exists()

    def load_rng_state(self, i: int) -> dict | None:
        path = self.ckpt_dir(i) / RNG_FILE
        if not path.exists():
            return None
        return torch.load(path, map_location="cpu", weights_only=True)

    def weights_vector(self, i: int, *, dtype=torch.float32) -> torch.Tensor:
        """W_i flattened in `param_order` -- the vector all L2 metrics operate on."""
        sd = self.load_model_state(i)
        prefix = "_orig_mod."
        sd = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items()}
        parts = []
        for name in self.param_order:
            if name not in sd:
                raise KeyError(f"parameter {name} missing from checkpoint {i} of {self.root}")
            parts.append(sd[name].reshape(-1).to(dtype))
        return torch.cat(parts)

    # -- integrity and pruning --------------------------------------------------------
    def verify_integrity(self) -> list[str]:
        """Recompute every recorded hash. Returns a list of problems (empty == clean)."""
        problems: list[str] = []
        for rec in self.records:
            for name, digest in rec.files.items():
                path = self.ckpt_dir(rec.index) / name
                if not path.exists():
                    problems.append(f"ckpt_{rec.index:03d}/{name}: missing")
                elif sha256_file(path) != digest:
                    problems.append(f"ckpt_{rec.index:03d}/{name}: hash mismatch")
        return problems

    def prune_optim(self, keep: Iterable[int]) -> list[int]:
        """Delete optimizer states except for `keep`; record the loss of re-executability."""
        keep = set(int(k) for k in keep)
        dropped: list[int] = []
        for rec in self.records:
            if rec.index in keep:
                continue
            path = self.ckpt_dir(rec.index) / OPTIM_FILE
            if path.exists():
                path.unlink()
                dropped.append(rec.index)
        if dropped:
            for c in self.manifest[CHECKPOINTS_KEY]:
                if c["index"] in dropped:
                    c["files"].pop(OPTIM_FILE, None)
            self.manifest["pruned_optimizer_states"] = sorted(
                set(self.manifest.get("pruned_optimizer_states", [])) | set(dropped)
            )
            self.save_manifest()
        return dropped

    def disk_usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def __repr__(self) -> str:
        return (f"Transcript({self.root.name}, checkpoints={self.num_checkpoints}, "
                f"provenance={self.provenance.get('kind')})")
