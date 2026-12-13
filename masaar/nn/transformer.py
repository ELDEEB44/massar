from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[:, offset: offset + x.size(1)]


def scaled_dot_product_attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert n_heads % self.n_kv_heads == 0, "query heads must be a multiple of KV heads"
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_head)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.d_head)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.d_head)
        self.w_o = nn.Linear(n_heads * self.d_head, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x, heads):
        b, t, _ = x.shape
        return x.view(b, t, heads, self.d_head).transpose(1, 2)

    def forward(self, x, key_padding_mask=None, causal=False, past_kv=None, use_cache=False):
        b, t, _ = x.shape
        q = self._split(self.w_q(x), self.n_heads)
        k = self._split(self.w_k(x), self.n_kv_heads)
        v = self._split(self.w_v(x), self.n_kv_heads)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        mask = None
        t_k = k.size(2)
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]
        if causal:
            causal_mask = torch.ones(t, t_k, dtype=torch.bool, device=x.device).tril(diagonal=t_k - t)
            mask = causal_mask if mask is None else mask & causal_mask
        out, weights = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.drop(self.w_o(out)), weights, present


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, n_kv_heads=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, causal=False, past_kv=None, use_cache=False):
        a, w, present = self.attn(self.ln1(x), key_padding_mask, causal, past_kv, use_cache)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x, w, present


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.d_model, self.pad_id = d_model, pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):
        mask = ids != self.pad_id
        x = self.drop(self.pos(self.embed(ids) * math.sqrt(self.d_model)))
        attentions = []
        for block in self.blocks:
            x, w, _ = block(x, key_padding_mask=mask)
            attentions.append(w)
        return self.ln(x), mask, attentions


class TopicClassifier(nn.Module):

    def __init__(self, vocab_size, n_classes, **kw):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, **kw)
        self.head = nn.Linear(self.encoder.d_model, n_classes)

    def embed(self, ids):
        h, mask, attn = self.encoder(ids)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        return pooled, attn

    def forward(self, ids):
        pooled, attn = self.embed(ids)
        return self.head(pooled), attn


def pad_batch(seqs: list[list[int]], pad_id: int, max_len: int) -> torch.Tensor:
    seqs = [s[:max_len] or [pad_id] for s in seqs]
    width = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (width - len(s)) for s in seqs], dtype=torch.long)
