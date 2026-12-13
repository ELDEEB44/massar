from __future__ import annotations

import torch
import torch.nn.functional as F


def greedy(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits))


def filtered_probs(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    logits = logits.float() / max(temperature, 1e-6)
    if top_k and 0 < top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, order = probs.sort(descending=True)
        cumulative = sorted_p.cumsum(0)
        keep_sorted = (cumulative - sorted_p) < top_p
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[order[keep_sorted]] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    return probs


def sample(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
           generator: torch.Generator | None = None) -> int:
    if temperature <= 0:
        return greedy(logits)
    probs = filtered_probs(logits, temperature, top_k, top_p)
    return int(torch.multinomial(probs, 1, generator=generator))


def beam_search(next_logits, prompt: list[int], beams: int = 4, steps: int = 20, eos: int | None = None,
                length_penalty: float = 0.7) -> list[tuple[list[int], float]]:
    alive = [(list(prompt), 0.0)]
    done: list[tuple[list[int], float]] = []
    for _ in range(steps):
        cand = []
        for seq, score in alive:
            logp = torch.log_softmax(next_logits(seq).float(), -1)
            top = logp.topk(beams)
            for lp, tok in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((seq + [tok], score + lp))
        cand.sort(key=lambda x: -x[1])
        alive = []
        for seq, score in cand[: beams * 2]:
            if eos is not None and seq[-1] == eos:
                done.append((seq, score))
            elif len(alive) < beams:
                alive.append((seq, score))
        if not alive:
            break
    done.extend(alive)
    norm = lambda s, sc: sc / max(1, len(s) - len(prompt)) ** length_penalty
    return sorted(done, key=lambda x: -norm(*x))[:beams]
