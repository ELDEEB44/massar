from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, input_mask: torch.Tensor | None = None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))
        self.register_buffer("input_mask", input_mask if input_mask is not None else torch.ones(d_in))

    def forward(self, x):
        return self.net(x * self.input_mask)


class TopKRouter(nn.Module):
    def __init__(self, d_in, n_experts, k=2):
        super().__init__()
        self.k = k
        self.gate = nn.Linear(d_in, n_experts)

    def forward(self, x):
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = probs.topk(self.k, dim=-1)
        top_w = top_p / top_p.sum(-1, keepdim=True)
        mask = torch.zeros_like(probs).scatter(-1, top_i, 1.0)
        return top_w, top_i, probs, mask


class MoELayer(nn.Module):
    def __init__(self, d_in, d_out, n_experts=4, k=2, d_hidden=32, input_masks: list[torch.Tensor] | None = None):
        super().__init__()
        masks = input_masks or [None] * n_experts
        self.experts = nn.ModuleList(Expert(d_in, d_hidden, d_out, m) for m in masks)
        self.router = TopKRouter(d_in, n_experts, k)

    def forward(self, x):
        top_w, top_i, probs, mask = self.router(x)
        expert_out = torch.stack([e(x) for e in self.experts], dim=-2)
        combine = torch.zeros_like(probs).scatter(-1, top_i, top_w)
        y = (combine.unsqueeze(-1) * expert_out).sum(-2)
        return y, probs, mask, expert_out, combine


def load_balancing_loss(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = probs.size(-1)
    k = mask.sum(-1).mean()
    f = mask.reshape(-1, n).mean(0) / k
    p = probs.reshape(-1, n).mean(0)
    return n * torch.dot(f, p)


def expert_utilization(mask: torch.Tensor) -> list[float]:
    n = mask.size(-1)
    counts = mask.reshape(-1, n).sum(0)
    return (100 * counts / counts.sum().clamp_min(1)).tolist()


FEATURES = [
    "concept_coverage", "similarity_to_reference", "similarity_to_question", "topic_confidence", "validity",
    "length_adequacy", "reasoning", "specificity", "verification", "structure", "no_filler", "sentence_shape",
]
EXPERT_NAMES = ["Technical knowledge", "Communication", "Problem solving", "Answer relevance"]
EXPERT_FEATURES = {
    "Technical knowledge": ["concept_coverage", "similarity_to_reference", "topic_confidence", "validity", "specificity"],
    "Communication": ["structure", "no_filler", "sentence_shape", "length_adequacy", "validity"],
    "Problem solving": ["reasoning", "verification", "specificity", "concept_coverage", "validity"],
    "Answer relevance": ["similarity_to_question", "similarity_to_reference", "topic_confidence", "validity"],
}
CRITERIA = ["technical", "relevance", "depth", "problem_solving", "communication", "completeness"]


class MoEEvaluator(nn.Module):
    def __init__(self, k: int = 2, d_hidden: int = 32):
        super().__init__()
        masks = [torch.tensor([1.0 if f in EXPERT_FEATURES[name] else 0.0 for f in FEATURES]) for name in EXPERT_NAMES]
        self.moe = MoELayer(len(FEATURES), len(CRITERIA), n_experts=len(EXPERT_NAMES), k=k, d_hidden=d_hidden, input_masks=masks)

    def forward(self, features):
        y, probs, mask, expert_out, combine = self.moe(features)
        return torch.sigmoid(y) * 100, probs, mask, torch.sigmoid(expert_out) * 100, combine
