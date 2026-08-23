"""The GPT-2 model and its ModelAdapter -- one file, one model family.

The network is Andrej Karpathy's nanoGPT `model.py` (MIT), which this repository is built
on; it is vendored here rather than left at the repo root so there is exactly one model
definition in the project and no second training/config stack around it.

References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
   https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
   https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py

Changes from upstream nanoGPT, all of them forced by the Proof-of-Training-Data protocol:

  * `GPT.__init__` no longer initializes weights from the global RNG. Under the protocol,
    W_0 = G_r(s) is a pure function of the dataset-derived seed (paper Section 4.3), so
    initialization is always an explicit, seeded call to `NanoGPTAdapter.init_parameters`.
    Doing it twice would both waste work and consume global RNG state that the
    reproducibility argument depends on.
  * `from_pretrained`, `generate` and `crop_block_size` are removed: a PoTD transcript must
    start from G_r(s), never from published GPT-2 weights, and nothing in the protocol
    samples text or resizes a context window. (Dropping `from_pretrained` also removes the
    `transformers` dependency.)
  * `NanoGPTAdapter` adds the two things the protocol needs on top of the network: seeded
    initialization, and per-datapoint loss (nanoGPT's forward only returns the batch mean,
    but M(d, W) is defined per datapoint).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                ),
            )

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0, is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs

        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304  # GPT-2's 50257, padded to a multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True  # True: bias in Linears and LayerNorms, like GPT-2


class GPT(nn.Module):
    """Weights are left at torch's module defaults; call the adapter's `init_parameters`."""

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # weight tying: https://paperswithcode.com/method/weight-tying
        self.transformer.wte.weight = self.lm_head.weight

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Number of parameters; position embeddings excluded by default.

        The token embeddings would be too, except that weight tying makes them the final
        layer's weights, so they are counted.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        )
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)  # (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # inference-time mini-optimization: only the last position
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type,
                             verbose: bool = False):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        # Any parameter that is 2D is weight decayed: all matmul/embedding weights decay,
        # all biases and layernorms do not.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        if verbose:
            print(
                f"decayed tensors: {len(decay_params)} "
                f"({sum(p.numel() for p in decay_params):,} params), "
                f"non-decayed: {len(nodecay_params)} "
                f"({sum(p.numel() for p in nodecay_params):,} params), fused AdamW: {use_fused}"
            )
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)

    def flops_per_token(self) -> int:
        """Training (forward+backward) FLOPs per token, per PaLM Appendix B: 6*N + 12*L*H*Q*T.

        A forward-only (inference) pass is exactly 1/3 of this under the same formula, which is the
        ratio the Verifier's compute accounting (potd/cost.py, Appendix A.1) uses.
        """
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        return 6 * N + 12 * L * H * Q * T

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """Model flops utilization, as a fraction of A100 bfloat16 peak FLOPS.

        FLOP count per PaLM Appendix B: https://arxiv.org/abs/2204.02311
        """
        flops_per_iter = self.flops_per_token() * self.config.block_size * fwdbwd_per_iter
        return (flops_per_iter / dt) / 312e12


# ---------------------------------------------------------------------------------------
# adapter
# ---------------------------------------------------------------------------------------

class NanoGPTAdapter:
    """Everything the protocol code is allowed to know about this model family."""

    kind = "nanogpt"

    def __init__(self, model_spec, *, device: str = "cpu"):
        self.spec = model_spec
        self.device = device
        self.module: GPT = GPT(
            GPTConfig(
                block_size=model_spec.block_size,
                vocab_size=model_spec.vocab_size,
                n_layer=model_spec.n_layer,
                n_head=model_spec.n_head,
                n_embd=model_spec.n_embd,
                dropout=model_spec.dropout,
                bias=model_spec.bias,
            )
        )
        self._ddp = None  # set when wrapped in DistributedDataParallel

    # -- identity ---------------------------------------------------------------------
    @property
    def config(self) -> GPTConfig:
        return self._core().config

    def num_params(self, non_embedding: bool = True) -> int:
        return self._core().get_num_params(non_embedding=non_embedding)

    def param_order(self) -> list[str]:
        """Canonical flattening order for weight-space metrics.

        `named_parameters()` rather than `state_dict()` so the tied wte/lm_head weight is
        counted once -- otherwise every L2 distance would be inflated by that tensor. Read off
        `_core()`, so the names match `state_dict()` and `flat_param_vector()` whether or not
        the module is wrapped in DDP or torch.compile.
        """
        return [name for name, _ in self._core().named_parameters()]

    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float) -> float:
        # Through `_core()`: DDP forwards no attribute access, so reaching for this on the
        # wrapper raises AttributeError mid-training-loop (trainer.py:320) on a multi-GPU run.
        return self._core().estimate_mfu(fwdbwd_per_iter, dt)

    def flops_per_token(self) -> int:
        """Training (fwd+bwd) FLOPs per token -- the unit potd/cost.py weighs verifier vs prover in."""
        return self._core().flops_per_token()

    # -- G_r --------------------------------------------------------------------------
    @torch.no_grad()
    def init_parameters(self, generator: torch.Generator) -> None:
        """W_0 = G_r(s).

        Same distributions and same traversal order as upstream nanoGPT's `_init_weights`
        (normal(0, 0.02) for Linear and Embedding weights, zeros for biases, and the GPT-2
        scaled init std = 0.02/sqrt(2*n_layer) for residual projections), but every draw
        comes from the seed-derived Generator, so W_0 is a pure function of s.
        """
        n_layer = self.module.config.n_layer

        def _init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                module.weight.normal_(mean=0.0, std=0.02, generator=generator)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(mean=0.0, std=0.02, generator=generator)

        self.module.apply(_init)
        for name, p in self.module.named_parameters():
            if name.endswith("c_proj.weight"):
                p.normal_(mean=0.0, std=0.02 / math.sqrt(2 * n_layer), generator=generator)
        # LayerNorm weights/biases are ones/zeros by construction: no RNG consumed.

    # -- state ------------------------------------------------------------------------
    def to(self, device: str) -> "NanoGPTAdapter":
        self.device = device
        self.module.to(device)
        return self

    def state_dict(self) -> dict:
        return self._core().state_dict()

    # Wrappers that rename parameters, outermost first: DDP prefixes `module.`, torch.compile
    # prefixes `_orig_mod.`. `Trainer.build` nests them as DDP(compile(GPT)).
    _WRAPPER_ATTRS = ("module", "_orig_mod")

    def _core(self) -> GPT:
        """The underlying GPT, with DDP and torch.compile both unwrapped.

        Everything the protocol writes to disk -- `param_order`, `state_dict`,
        `flat_param_vector` -- must speak the *unwrapped* parameter names, and all three must
        agree. Reading any of them off a wrapper instead records a transcript whose
        `param_order` no fresh adapter can key back to its checkpoints, which breaks every
        weight-space metric and every check on exactly the tiers that set `compile: true` or
        train on more than one GPU.
        """
        m = self.module
        for _ in range(len(self._WRAPPER_ATTRS)):
            if isinstance(m, GPT):
                break
            for attr in self._WRAPPER_ATTRS:
                inner = getattr(m, attr, None)
                if isinstance(inner, nn.Module):
                    m = inner
                    break
        return m

    def load_state_dict(self, sd: dict, *, strict: bool = True) -> None:
        # torch.compile prefixes parameter names; strip it as nanoGPT did at train.py:174.
        prefix = "_orig_mod."
        cleaned = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items()}
        self._core().load_state_dict(cleaned, strict=strict)

    def flat_param_vector(self, *, dtype=torch.float32) -> torch.Tensor:
        """All parameters concatenated in `param_order()`, on CPU, for L2 metrics."""
        with torch.no_grad():
            parts = [
                p.detach().reshape(-1).to("cpu", dtype)
                for _, p in self._core().named_parameters()
            ]
        return torch.cat(parts) if parts else torch.zeros(0, dtype=dtype)

    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: tuple[float, float], device_type: str,
                             verbose: bool = False):
        return self._core().configure_optimizers(
            weight_decay, learning_rate, betas, device_type, verbose=verbose
        )

    def train_mode(self) -> None:
        self.module.train()

    def eval_mode(self) -> None:
        self.module.eval()

    def parameters(self):
        return self.module.parameters()

    def wrap_ddp(self, local_rank: int) -> None:
        from torch.nn.parallel import DistributedDataParallel as DDP

        self.module = DDP(self.module, device_ids=[local_rank])

    def set_grad_sync(self, enabled: bool) -> None:
        """DDP syncs gradients only on the last micro-step (cf. nanoGPT train.py:298)."""
        if hasattr(self.module, "require_backward_grad_sync"):
            self.module.require_backward_grad_sync = enabled

    # -- losses -----------------------------------------------------------------------
    def batch_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy over the batch -- the training objective."""
        _, loss = self.module(x, y)
        return loss

    @torch.no_grad()
    def per_datapoint_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """L(d, W) per row: mean next-token cross-entropy over that sequence."""
        logits, _ = self.module(x, y)
        b, t, v = logits.shape
        tok = F.cross_entropy(
            logits.reshape(b * t, v).float(), y.reshape(b * t),
            ignore_index=-1, reduction="none",
        )
        return tok.view(b, t).mean(dim=1)


def build(model_spec, *, device: str = "cpu") -> NanoGPTAdapter:
    return NanoGPTAdapter(model_spec, device=device)
