"""Name -> builder tables, so the model and corpus are pure config choices.

Adding Pythia later is a two-line change here plus a new adapter module; nothing in
metrics/, attacks/ or verify.py needs to know which family is in use.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

import torch


@runtime_checkable
class ModelAdapter(Protocol):
    """The whole surface the protocol code is allowed to rely on."""

    kind: str

    def num_params(self, non_embedding: bool = ...) -> int: ...
    def param_order(self) -> list[str]: ...
    def init_parameters(self, generator: torch.Generator) -> None: ...
    def to(self, device: str): ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, sd: dict, *, strict: bool = ...) -> None: ...
    def flat_param_vector(self, *, dtype=...) -> torch.Tensor: ...
    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: tuple[float, float], device_type: str): ...
    def train_mode(self) -> None: ...
    def eval_mode(self) -> None: ...
    def parameters(self): ...
    def batch_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor: ...
    def per_datapoint_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor: ...


_MODEL_BUILDERS: dict[str, Callable[..., ModelAdapter]] = {}


def register_model(name: str, builder: Callable[..., ModelAdapter]) -> None:
    _MODEL_BUILDERS[name] = builder


def build_model(model_spec, *, device: str = "cpu") -> ModelAdapter:
    name = model_spec.name
    if name not in _MODEL_BUILDERS:
        _lazy_register(name)
    if name not in _MODEL_BUILDERS:
        raise KeyError(
            f"unknown model '{name}'; registered: {sorted(_MODEL_BUILDERS)}. "
            "Add a builder via potd.registry.register_model()."
        )
    return _MODEL_BUILDERS[name](model_spec, device=device)


def _lazy_register(name: str) -> None:
    """Import adapters on demand so torch/model.py load only when actually needed."""
    if name in ("nanogpt", "gpt2"):
        from .models import nanogpt

        register_model("nanogpt", nanogpt.build)
        register_model("gpt2", nanogpt.build)
    # Future: elif name.startswith("pythia"): from .models import hf_causal ...


def available_models() -> list[str]:
    for candidate in ("nanogpt",):
        _lazy_register(candidate)
    return sorted(_MODEL_BUILDERS)
