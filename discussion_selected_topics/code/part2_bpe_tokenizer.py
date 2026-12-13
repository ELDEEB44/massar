from __future__ import annotations

import json
import re
from collections import Counter

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
EOW = "</w>"
SPECIALS = ["<pad>", "<unk>", "<cls>"]


def pre_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


class BPETokenizer:
    def __init__(self, merges: list[tuple[str, str]] | None = None, vocab: dict[str, int] | None = None):
        self.merges: list[tuple[str, str]] = merges or []
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[str, int] = vocab or {s: i for i, s in enumerate(SPECIALS)}
        self._cache: dict[str, list[str]] = {}

    @classmethod
    def train(cls, texts: list[str], num_merges: int = 800) -> "BPETokenizer":
        words = Counter(w for t in texts for w in pre_tokenize(t))
        splits = {w: list(w) + [EOW] for w in words}
        merges: list[tuple[str, str]] = []
        for _ in range(num_merges):
            pairs: Counter = Counter()
            for w, freq in words.items():
                sym = splits[w]
                for a, b in zip(sym, sym[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best, count = pairs.most_common(1)[0]
            if count < 2:
                break
            merges.append(best)
            merged = best[0] + best[1]
            for w in words:
                sym = splits[w]
                i, out = 0, []
                while i < len(sym):
                    if i < len(sym) - 1 and sym[i] == best[0] and sym[i + 1] == best[1]:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(sym[i])
                        i += 1
                splits[w] = out
        vocab = {s: i for i, s in enumerate(SPECIALS)}
        symbols = sorted({c for w in words for c in w} | {EOW})
        for s in symbols + [a + b for a, b in merges]:
            vocab.setdefault(s, len(vocab))
        return cls(merges, vocab)

    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        sym = list(word) + [EOW]
        while len(sym) > 1:
            ranked = [(self.ranks.get((a, b), 10**9), i) for i, (a, b) in enumerate(zip(sym, sym[1:]))]
            rank, i = min(ranked)
            if rank == 10**9:
                break
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
        self._cache[word] = sym
        return sym

    def tokenize(self, text: str) -> list[str]:
        return [s for w in pre_tokenize(text) for s in self._bpe(w)]

    def encode(self, text: str, max_len: int | None = None, add_cls: bool = False) -> list[int]:
        unk = self.vocab["<unk>"]
        ids = [self.vocab.get(t, unk) for t in self.tokenize(text)]
        if add_cls:
            ids = [self.vocab["<cls>"]] + ids
        return ids[:max_len] if max_len else ids

    def decode(self, ids: list[int]) -> str:
        inv = {i: s for s, i in self.vocab.items()}
        text = "".join(inv.get(i, "") for i in ids if i >= len(SPECIALS))
        return text.replace(EOW, " ").strip()

    def tokens_per_word(self, text: str) -> float:
        words = pre_tokenize(text)
        return len(self.tokenize(text)) / max(len(words), 1)

    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]

    def __len__(self) -> int:
        return len(self.vocab)

    def to_json(self) -> str:
        return json.dumps({"merges": [list(m) for m in self.merges], "vocab": self.vocab})

    @classmethod
    def from_json(cls, data: str) -> "BPETokenizer":
        d = json.loads(data)
        return cls([tuple(m) for m in d["merges"]], d["vocab"])
