"""Typed, hierarchical configuration for the PoTD experiments.

Replaces nanoGPT's configurator.py, which is exec'd into the caller's globals() and
asserts `type(new) == type(old)` (configurator.py:42) -- so an int-defaulted key can never
receive a float, and nested protocol parameters have nowhere to live.

Here: frozen dataclasses + YAML files with `extends:` inheritance + dotted CLI overrides
(`--train.max_steps=40`). Unknown keys are hard errors; int->float widening is allowed.
Every spec round-trips through `to_dict()` so the exact configuration is recorded in each
transcript manifest.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

from . import constants, paths


@dataclass(frozen=True)
class ModelSpec:
    """Architecture. `name` selects a builder from potd.registry."""

    name: str = "nanogpt"
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    block_size: int = 1024
    dropout: float = 0.0
    bias: bool = False
    vocab_size: int = 50304


@dataclass(frozen=True)
class DataSpec:
    """The corpus that becomes D, plus reserve pools that must never be part of D."""

    name: str = "shakespeare"
    tokens_file: str = paths.DEFAULT_TOKENS_FILE
    # label -> path of an undisclosed datapoint pool, for the data-addition attack
    pools: dict[str, str] = field(default_factory=dict)

    def tokens_path(self) -> Path:
        return paths.corpus_dir(self.name) / self.tokens_file


@dataclass(frozen=True)
class TrainSpec:
    """Hyperparameters M (the part the Prover declares and the Verifier re-executes)."""

    micro_batch_size: int = 12
    grad_accum_steps: int = 40
    steps_per_segment: int = 1000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 2000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    device: str = "cpu"
    dtype: str = "float32"  # float32 | bfloat16 | float16
    compile: bool = False
    # "strict": fixed seeds + deterministic kernels + no TF32 -> bitwise reproducible, so
    # the Eq. 1 error of an honest re-execution is exactly 0.
    # "realistic": stock kernels, i.e. the paper's irreducible hardware noise c ~ C.
    determinism: str = "strict"
    hw_noise_replicate: int = 0
    eval_micro_batch_size: int = 4
    eval_datapoints: int = 64  # how many D_v points the val loss at each checkpoint uses
    log_every: int = 10


@dataclass(frozen=True)
class ProtocolSpec:
    """The Verifier's knobs (Appendix A parameters)."""

    num_segments: int = 18  # m
    n_val: int | None = None  # n_v; None -> one segment's worth (k)
    alpha: float = 0.01  # fraction of data the Verifier computes losses on
    p_quantiles: list[float] = field(default_factory=lambda: [0.1, 0.2])
    beta: int = 2  # nearby-checkpoint window for memorization plots
    sigma: int = 2  # extra random segments added to Q
    epsilon: float | None = None  # Eq. 1 acceptance threshold; None -> calibrate
    s_rand: int = 0  # the Prover's 32-bit contribution to s
    # Appendix B (phase 4) data-order test: n_t is how many datapoints per claimed segment the test
    # scores (None -> every sampled point the claimed order assigns to the segment); order_test_c is
    # the null success probability of the binomial test (0.5 -- above/below the median is a coin flip
    # for data unrelated to the weights). Both are Verifier knobs, recorded in the manifest.
    n_t: int | None = None
    order_test_c: float = 0.5


@dataclass(frozen=True)
class ExperimentSpec:
    tier: str = "test"
    run_id: str = constants.HONEST_RUN
    notes: str = ""
    model: ModelSpec = field(default_factory=ModelSpec)
    data: DataSpec = field(default_factory=DataSpec)
    train: TrainSpec = field(default_factory=TrainSpec)
    protocol: ProtocolSpec = field(default_factory=ProtocolSpec)

    # -- derived quantities ----------------------------------------------------------
    @property
    def datapoints_per_step(self) -> int:
        """How many datapoints one optimizer step consumes (world-size invariant)."""
        return self.train.micro_batch_size * self.train.grad_accum_steps

    @property
    def datapoints_per_segment(self) -> int:
        """k = n/m, the segment size, in datapoints."""
        return self.datapoints_per_step * self.train.steps_per_segment

    @property
    def max_steps(self) -> int:
        return self.train.steps_per_segment * self.protocol.num_segments

    @property
    def tokens_per_step(self) -> int:
        return self.datapoints_per_step * self.model.block_size

    @property
    def n_val(self) -> int:
        """n_v. Unspecified in the paper; defaults to one segment's worth (k)."""
        if self.protocol.n_val is not None:
            return self.protocol.n_val
        return self.datapoints_per_segment

    def validate(self) -> "ExperimentSpec":
        t, p, m = self.train, self.protocol, self.model
        if t.determinism not in ("strict", "realistic"):
            raise ValueError(f"train.determinism must be 'strict' or 'realistic', got {t.determinism!r}")
        if t.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"train.dtype must be float32|bfloat16|float16, got {t.dtype!r}")
        if t.warmup_steps >= self.max_steps:
            raise ValueError(
                f"train.warmup_steps ({t.warmup_steps}) must be < total steps ({self.max_steps})"
            )
        if not 0.0 < p.alpha <= 1.0:
            raise ValueError(f"protocol.alpha must be in (0, 1], got {p.alpha}")
        if any(not 0.0 < q < 1.0 for q in p.p_quantiles):
            raise ValueError(f"protocol.p_quantiles must all be in (0, 1), got {p.p_quantiles}")
        if not 0.0 < p.order_test_c < 1.0:
            raise ValueError(f"protocol.order_test_c must be in (0, 1), got {p.order_test_c}")
        if p.n_t is not None and p.n_t <= 0:
            raise ValueError(f"protocol.n_t must be positive or null, got {p.n_t}")
        if m.n_embd % m.n_head:
            raise ValueError(f"n_embd ({m.n_embd}) must be divisible by n_head ({m.n_head})")
        if t.determinism == "strict" and t.device.startswith("mps"):
            raise ValueError(
                "strict determinism is not reliable on mps; use device=cpu for strict runs "
                "or set train.determinism=realistic"
            )
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def summary(self) -> dict:
        return {
            "tier": self.tier,
            "run_id": self.run_id,
            "segments_m": self.protocol.num_segments,
            "steps_per_segment": self.train.steps_per_segment,
            "total_steps": self.max_steps,
            "datapoints_per_step": self.datapoints_per_step,
            "datapoints_per_segment_k": self.datapoints_per_segment,
            "tokens_per_step": self.tokens_per_step,
            "total_tokens": self.tokens_per_step * self.max_steps,
            "n_val": self.n_val,
            "alpha": self.protocol.alpha,
            "determinism": self.train.determinism,
            "device": self.train.device,
        }


# ---------------------------------------------------------------------------------------
# YAML loading with `extends:` inheritance and strict, type-coercing construction
# ---------------------------------------------------------------------------------------

def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml_chain(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"circular `extends` chain at {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_path = (path.parent / parent) if not Path(parent).is_absolute() else Path(parent)
    return _deep_merge(_load_yaml_chain(parent_path, _seen + (path,)), raw)


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    origin = get_origin(annotation)
    if origin is not None:
        args = get_args(annotation)
        # Optional[X] / X | None
        non_none = [a for a in args if a is not type(None)]
        if type(None) in args:
            if value is None:
                return None
            if len(non_none) == 1:
                return _coerce(value, non_none[0], where)
            return value
        if origin in (list, tuple):
            if not isinstance(value, (list, tuple)):
                raise TypeError(f"{where}: expected a list, got {type(value).__name__}")
            inner = args[0] if args else Any
            seq = [_coerce(v, inner, f"{where}[{i}]") for i, v in enumerate(value)]
            return list(seq) if origin is list else tuple(seq)
        if origin is dict:
            if not isinstance(value, dict):
                raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
            kt, vt = (args + (Any, Any))[:2]
            return {_coerce(k, kt, where): _coerce(v, vt, f"{where}.{k}") for k, v in value.items()}
        return value
    if annotation is Any:
        return value
    if annotation is bool:
        if isinstance(value, bool):
            return value
        raise TypeError(f"{where}: expected a bool, got {value!r}")
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{where}: expected an int, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{where}: expected a float, got {value!r}")
        return float(value)  # int -> float widening, which configurator.py forbids
    if annotation is str:
        if not isinstance(value, str):
            raise TypeError(f"{where}: expected a str, got {value!r}")
        return value
    return value


def _build(cls, data: dict, where: str = ""):
    if not isinstance(data, dict):
        raise TypeError(f"{where or cls.__name__}: expected a mapping, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(
            f"unknown config key(s) {unknown} under {where or cls.__name__.lower()}; "
            f"valid keys: {sorted(known)}"
        )
    # `from __future__ import annotations` makes field.type a string, so resolve for real.
    hints = get_type_hints(cls)
    kwargs = {}
    for name, value in data.items():
        annotation = hints[name]
        loc = f"{where}.{name}" if where else name
        if isinstance(annotation, type) and is_dataclass(annotation):
            kwargs[name] = _build(annotation, value, loc)
        else:
            kwargs[name] = _coerce(value, annotation, loc)
    return cls(**kwargs)


def parse_override(text: str) -> tuple[list[str], Any]:
    """`train.steps_per_segment=10` -> (["train", "steps_per_segment"], 10).

    A leading `--` is accepted so both `--set train.device=mps` and the nanoGPT-style
    `--train.device=mps` spelling work.
    """
    text = text[2:] if text.startswith("--") else text
    if "=" not in text:
        raise ValueError(f"override must look like section.key=value, got {text!r}")
    key, _, val = text.partition("=")
    try:
        parsed = ast.literal_eval(val)
    except (SyntaxError, ValueError):
        parsed = val  # bare strings such as device=cuda
    return key.split("."), parsed


def apply_overrides(data: dict, overrides: list[str]) -> dict:
    out = dict(data)
    for text in overrides:
        path, value = parse_override(text)
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot descend into {'.'.join(path)}: {part} is a scalar")
        node[path[-1]] = value
    return out


def load(config_path: str | Path, overrides: list[str] | None = None) -> ExperimentSpec:
    """Load a YAML config (following `extends:`) and apply dotted CLI overrides."""
    data = _load_yaml_chain(Path(config_path))
    if overrides:
        data = apply_overrides(data, overrides)
    return _build(ExperimentSpec, data).validate()


def from_dict(data: dict) -> ExperimentSpec:
    return _build(ExperimentSpec, data).validate()
