from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..nn.moe import MoEEvaluator
from ..nn.inference import TinyCausalLM
from ..nn.lm import LM_CONFIG
from ..nn.rnn import GRUClassifier, RecurrentClassifier
from ..nn.word2vec import SkipGram
from ..nn.tokenizer import BPETokenizer
from ..nn.transformer import TopicClassifier
from ..question_bank import TOPICS, corpus
from .embeddings import build_embedder

MAX_LEN = 96


@dataclass
class Toolkit:
    tokenizer: BPETokenizer
    classifier: TopicClassifier
    moe: MoEEvaluator | None
    meta: dict = field(default_factory=dict)
    embedder: object = None
    gru: GRUClassifier | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.classifier.eval()
        if self.moe is not None:
            self.moe.eval()
        if self.gru is not None:
            self.gru.eval()
        if self.embedder is None:
            self.embedder = build_embedder(self.tokenizer, corpus())

    @torch.no_grad()
    def topic_probs(self, text: str) -> dict[str, float]:
        ids = torch.tensor([self.tokenizer.encode(text, MAX_LEN) or [self.tokenizer.pad_id]])
        logits, _ = self.classifier(ids)
        p = torch.softmax(logits[0], -1)
        return {t: float(p[i]) for i, t in enumerate(TOPICS)}

    @torch.no_grad()
    def gru_topic_probs(self, text: str):
        ids = torch.tensor([self.tokenizer.encode(text, MAX_LEN) or [self.tokenizer.pad_id]])
        logits, gates = self.gru(ids)
        p = torch.softmax(logits[0], -1)
        return {t: float(p[i]) for i, t in enumerate(TOPICS)}, gates[0].tolist()

    @torch.no_grad()
    def attention(self, text: str, max_tokens: int = 24):
        ids = self.tokenizer.encode(text, max_tokens)
        tokens = self.tokenizer.tokenize(text)[:max_tokens]
        _, attn = self.classifier(torch.tensor([ids]))
        return tokens, [a[0] for a in attn]


def load_toolkit(artifacts: Path | None = None, train_if_missing: bool = True) -> Toolkit:
    from ..training import ARTIFACTS, CLF_CONFIG, train_all

    path = artifacts or ARTIFACTS
    needed = ["tokenizer.json", "topic_classifier.pt", "gru_classifier.pt", "rnn_classifier.pt", "lstm_classifier.pt",
              "word2vec.pt", "tiny_lm.pt", "moe_evaluator.pt", "meta.json"]
    if not all((path / n).exists() for n in needed):
        if not train_if_missing:
            raise FileNotFoundError(f"Model artifacts missing in {path}. Run: python -m masaar.training")
        train_all(path, verbose=False)
    tok = BPETokenizer.from_json((path / "tokenizer.json").read_text())
    clf = TopicClassifier(len(tok), len(TOPICS), pad_id=tok.pad_id, **CLF_CONFIG)
    clf.load_state_dict(torch.load(path / "topic_classifier.pt", map_location="cpu"))
    moe = MoEEvaluator()
    moe.load_state_dict(torch.load(path / "moe_evaluator.pt", map_location="cpu"))
    gru = GRUClassifier(len(tok), len(TOPICS), pad_id=tok.pad_id)
    gru.load_state_dict(torch.load(path / "gru_classifier.pt", map_location="cpu"))
    extra = {}
    for arch in ("rnn", "lstm"):
        m = RecurrentClassifier(len(tok), len(TOPICS), cell=arch, pad_id=tok.pad_id)
        m.load_state_dict(torch.load(path / f"{arch}_classifier.pt", map_location="cpu"))
        extra[arch] = m.eval()
    w = torch.load(path / "word2vec.pt", map_location="cpu")
    w2v = SkipGram(w["vocab"], w["dim"])
    w2v.load_state_dict(w["state"])
    extra["word2vec"] = w2v.eval()
    lm = TinyCausalLM(vocab_size=len(tok), **LM_CONFIG)
    lm.load_state_dict(torch.load(path / "tiny_lm.pt", map_location="cpu"))
    extra["lm"] = lm.eval()
    meta = json.loads((path / "meta.json").read_text())
    return Toolkit(tok, clf, moe, meta, gru=gru, extra=extra)
