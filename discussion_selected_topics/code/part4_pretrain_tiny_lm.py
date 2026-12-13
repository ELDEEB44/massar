from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F

from .inference import TinyCausalLM

LM_CONFIG = dict(d_model=64, n_heads=4, n_layers=2, max_len=256)
CONTEXT = 64


def lm_corpus(bank, tok, held_out_every: int = 8):
    sep = tok.vocab["<cls>"]
    train, val = [], []
    for i, q in enumerate(bank):
        ids = tok.encode(q.text) + [sep] + tok.encode(q.reference) + [sep]
        (val if i % held_out_every == 0 else train).extend(ids)
    return train, val, sep


def _batches(stream, rng, n=32):
    starts = [rng.randrange(0, len(stream) - CONTEXT - 1) for _ in range(n)]
    x = torch.tensor([stream[s: s + CONTEXT] for s in starts])
    y = torch.tensor([stream[s + 1: s + CONTEXT + 1] for s in starts])
    return x, y


@torch.no_grad()
def perplexity(model, stream) -> float:
    model.eval()
    losses = []
    for s in range(0, len(stream) - CONTEXT - 1, CONTEXT):
        x = torch.tensor([stream[s: s + CONTEXT]])
        y = torch.tensor([stream[s + 1: s + CONTEXT + 1]])
        logits, _ = model(x)
        losses.append(F.cross_entropy(logits[0], y[0]).item())
    return math.exp(sum(losses) / max(len(losses), 1))


def train_lm(bank, tok, steps: int = 1200, seed: int = 0, eval_every: int = 25, patience: int = 200):
    import copy

    rng = random.Random(seed)
    torch.manual_seed(seed)
    train, val, _ = lm_corpus(bank, tok)
    model = TinyCausalLM(vocab_size=len(tok), **LM_CONFIG)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1)
    ppl_start = perplexity(model, val)
    curve, best, best_state, best_step = [], float("inf"), None, 0
    for step in range(steps):
        model.train()
        x, y = _batches(train, rng)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0:
            val_ppl = perplexity(model, val)
            curve.append([step, round(math.exp(min(loss.item(), 20)), 2), round(val_ppl, 1)])
            if val_ppl < best:
                best, best_state, best_step = val_ppl, copy.deepcopy(model.state_dict()), step
            elif step - best_step >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"train_tokens": len(train), "val_tokens": len(val), "steps_run": step + 1, "best_step": best_step,
                   "val_perplexity_before": round(ppl_start, 1), "train_perplexity": round(perplexity(model, train), 1),
                   "val_perplexity": round(perplexity(model, val), 1), "curve": curve,
                   "parameters": sum(p.numel() for p in model.parameters()), "vocab": len(tok)}


def next_logits_fn(model):
    @torch.no_grad()
    def f(ids):
        x = torch.tensor([ids[-CONTEXT:]])
        logits, _ = model(x)
        return logits[0, -1]
    return f
