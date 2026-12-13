from __future__ import annotations

import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..question_bank import BANK, ROLES
from ..training import _augment
from .lora import apply_lora, count_parameters
from .transformer import pad_batch


def run_lora_demo(toolkit, rank: int = 4, epochs: int = 25, seed: int = 0) -> dict:
    import copy

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = toolkit.tokenizer
    qs = [q for q in BANK if q.kind == "technical"]
    data = []
    for q in qs:
        for src in [q.text, q.reference] * 6:
            data.append((_augment(src, rng), ROLES.index(q.role)))
    rng.shuffle(data)
    split = int(0.8 * len(data))
    train, test = data[:split], data[split:]
    enc = lambda b: pad_batch([tok.encode(t, 96) for t, _ in b], tok.pad_id, 96)

    model = copy.deepcopy(toolkit.classifier)
    apply_lora(model.encoder, ("w_q", "w_v"), r=rank, alpha=2 * rank)
    model.head = nn.Linear(model.encoder.d_model, len(ROLES))
    trainable, total = count_parameters(model)

    def accuracy():
        model.eval()
        with torch.no_grad():
            pred = model(enc(test))[0].argmax(-1)
        return float((pred == torch.tensor([y for _, y in test])).float().mean())

    before = accuracy()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train), 32):
            b = train[i: i + 32]
            loss = F.cross_entropy(model(enc(b))[0], torch.tensor([y for _, y in b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = accuracy()
    return {"rank": rank, "trainable_params": trainable, "total_params": total,
            "trainable_pct": round(100 * trainable / total, 2), "accuracy_before": round(before, 3),
            "accuracy_after": round(after, 3), "chance": round(1 / len(ROLES), 3), "train_seconds": round(time.perf_counter() - t0, 1),
            "train_samples": len(train), "test_samples": len(test)}
