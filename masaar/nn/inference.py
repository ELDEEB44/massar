from __future__ import annotations

import copy
import time

import torch
import torch.nn as nn

from .decoding import sample
from .transformer import PositionalEncoding, TransformerBlock


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=256, d_model=64, n_heads=4, n_kv_heads=None, n_layers=2, max_len=512):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(TransformerBlock(d_model, n_heads, 4 * d_model, 0.0, n_kv_heads) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids, past=None, use_cache=False):
        offset = 0 if past is None else past[0][0].size(2)
        x = self.pos(self.embed(ids), offset)
        presents = []
        for i, block in enumerate(self.blocks):
            x, _, present = block(x, causal=True, past_kv=None if past is None else past[i], use_cache=use_cache)
            presents.append(present)
        return self.head(self.ln(x)), (presents if use_cache else None)


@torch.no_grad()
def generate(model: TinyCausalLM, prompt: list[int], steps: int, use_cache: bool, temperature: float = 0.0, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor([prompt])
    past = None
    out = list(prompt)
    start = time.perf_counter()
    for _ in range(steps):
        if use_cache:
            logits, past = model(ids if past is None else ids[:, -1:], past, use_cache=True)
        else:
            logits, _ = model(ids)
        nxt = sample(logits[0, -1], temperature=temperature, generator=gen)
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out, time.perf_counter() - start


def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch: int = 1, bytes_per_value: int = 2) -> int:
    return 2 * n_layers * batch * seq_len * n_kv_heads * head_dim * bytes_per_value


class Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        self.register_buffer("q_weight", torch.round(w / scale).clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale.float())
        self.register_buffer("bias", linear.bias.detach().clone() if linear.bias is not None else None)

    def forward(self, x):
        w = self.q_weight.float() * self.scale
        return nn.functional.linear(x, w, self.bias)


def quantize_int8(model: nn.Module) -> nn.Module:
    q = copy.deepcopy(model)
    for module in list(q.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, Int8Linear(child))
    return q


def linear_weight_bytes(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            total += m.weight.numel() * m.weight.element_size()
        elif isinstance(m, Int8Linear):
            total += m.q_weight.numel() * 1 + m.scale.numel() * 4
    return total


@torch.no_grad()
def magnitude_prune(model: nn.Module, amount: float) -> nn.Module:
    pruned = copy.deepcopy(model)
    for m in pruned.modules():
        if isinstance(m, nn.Linear) and amount > 0:
            w = m.weight
            k = int(amount * w.numel())
            if k > 0:
                threshold = w.abs().flatten().kthvalue(k).values
                w.mul_((w.abs() > threshold).float())
    return pruned


def sparsity(model: nn.Module) -> float:
    total = zeros = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            total += m.weight.numel()
            zeros += int((m.weight == 0).sum())
    return zeros / max(total, 1)
