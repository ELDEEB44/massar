from __future__ import annotations

import torch
import torch.nn as nn


class GRUCell(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.x2g = nn.Linear(d_in, 3 * d_hidden)
        self.h2zr = nn.Linear(d_hidden, 2 * d_hidden, bias=False)
        self.h2h = nn.Linear(d_hidden, d_hidden, bias=False)

    def forward(self, x, h):
        xz, xr, xh = self.x2g(x).chunk(3, dim=-1)
        hz, hr = self.h2zr(h).chunk(2, dim=-1)
        z = torch.sigmoid(xz + hz)
        r = torch.sigmoid(xr + hr)
        h_tilde = torch.tanh(xh + self.h2h(r * h))
        return (1 - z) * h + z * h_tilde, z


class GRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, d_embed: int = 64, d_hidden: int = 64, pad_id: int = 0):
        super().__init__()
        self.pad_id, self.d_hidden = pad_id, d_hidden
        self.embed = nn.Embedding(vocab_size, d_embed, padding_idx=pad_id)
        self.cell = GRUCell(d_embed, d_hidden)
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, ids):
        b, t = ids.shape
        x = self.embed(ids)
        mask = (ids != self.pad_id).float().unsqueeze(-1)
        h = x.new_zeros(b, self.d_hidden)
        gates = []
        for i in range(t):
            h_new, z = self.cell(x[:, i], h)
            h = mask[:, i] * h_new + (1 - mask[:, i]) * h
            gates.append(z.mean(-1))
        return self.head(h), torch.stack(gates, dim=1)


class VanillaRNNCell(nn.Module):

    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.x2h = nn.Linear(d_in, d_hidden)
        self.h2h = nn.Linear(d_hidden, d_hidden, bias=False)

    def forward(self, x, state):
        h = torch.tanh(self.x2h(x) + self.h2h(state))
        return h, h.abs().mean(-1, keepdim=True).expand_as(h)


class LSTMCell(nn.Module):

    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.d = d_hidden
        self.x2g = nn.Linear(d_in, 4 * d_hidden)
        self.h2g = nn.Linear(d_hidden, 4 * d_hidden, bias=False)
        with torch.no_grad():
            self.x2g.bias[d_hidden: 2 * d_hidden].fill_(1.0)

    def forward(self, x, state):
        h, c = state[..., : self.d], state[..., self.d:]
        i, f, g, o = (self.x2g(x) + self.h2g(h)).chunk(4, dim=-1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return torch.cat([h, c], -1), f


class RecurrentClassifier(nn.Module):

    def __init__(self, vocab_size: int, n_classes: int, cell: str = "lstm", d_embed: int = 64, d_hidden: int = 64, pad_id: int = 0):
        super().__init__()
        self.pad_id, self.d_hidden, self.kind = pad_id, d_hidden, cell
        self.embed = nn.Embedding(vocab_size, d_embed, padding_idx=pad_id)
        self.cell = LSTMCell(d_embed, d_hidden) if cell == "lstm" else VanillaRNNCell(d_embed, d_hidden)
        self.state_size = 2 * d_hidden if cell == "lstm" else d_hidden
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, ids):
        b, t = ids.shape
        x = self.embed(ids)
        mask = (ids != self.pad_id).float().unsqueeze(-1)
        state = x.new_zeros(b, self.state_size)
        gates = []
        for i in range(t):
            new, gate = self.cell(x[:, i], state)
            state = mask[:, i] * new + (1 - mask[:, i]) * state
            gates.append(gate.mean(-1))
        return self.head(state[:, : self.d_hidden]), torch.stack(gates, dim=1)
