from __future__ import annotations

import random
import re
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

WORD = re.compile(r"[a-z][a-z0-9\-]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class SkipGram(nn.Module):
    def __init__(self, vocab: list[str], dim: int = 48):
        super().__init__()
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        self.v = nn.Embedding(len(vocab), dim)
        self.u = nn.Embedding(len(vocab), dim)
        nn.init.uniform_(self.v.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.u.weight)

    def loss(self, centre, context, negatives):
        vc = self.v(centre)
        pos = F.logsigmoid((self.u(context) * vc).sum(-1))
        neg = F.logsigmoid(-(self.u(negatives) @ vc.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return -(pos + neg).mean()

    @torch.no_grad()
    def most_similar(self, word: str, k: int = 6) -> list[tuple[str, float]]:
        if word not in self.index:
            return []
        e = F.normalize(self.v.weight, dim=-1)
        sims = e @ e[self.index[word]]
        sims[self.index[word]] = -1
        top = sims.topk(k)
        return [(self.vocab[i], float(s)) for s, i in zip(top.values, top.indices)]


def train_word2vec(texts: list[str], dim: int = 48, window: int = 3, negatives: int = 5, epochs: int = 40,
                   min_count: int = 2, seed: int = 0) -> tuple[SkipGram, dict]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    sents = [words(t) for t in texts]
    counts = Counter(w for s in sents for w in s)
    vocab = sorted(w for w, c in counts.items() if c >= min_count)
    model = SkipGram(vocab, dim)
    idx = model.index
    pairs = []
    for s in sents:
        ids = [idx[w] for w in s if w in idx]
        for i, c in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    pairs.append((c, ids[j]))
    freq = torch.tensor([counts[w] for w in vocab], dtype=torch.float) ** 0.75
    noise = freq / freq.sum()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        rng.shuffle(pairs)
        for i in range(0, len(pairs), 512):
            batch = torch.tensor(pairs[i: i + 512])
            neg = torch.multinomial(noise, len(batch) * negatives, replacement=True).view(len(batch), negatives)
            loss = model.loss(batch[:, 0], batch[:, 1], neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, {"vocab": len(vocab), "pairs": len(pairs), "dim": dim, "final_loss": round(float(loss.detach()), 3)}
