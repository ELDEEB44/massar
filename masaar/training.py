from __future__ import annotations

import json
import random
import string
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .question_bank import BANK, TOPICS, corpus
from .nn.moe import CRITERIA, FEATURES, MoEEvaluator, expert_utilization, load_balancing_loss
from .nn.tokenizer import BPETokenizer
from .nn.lm import train_lm
from .nn.rnn import GRUClassifier, RecurrentClassifier
from .nn.word2vec import train_word2vec
from .nn.transformer import TopicClassifier, pad_batch

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
CLF_CONFIG = dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=128, dropout=0.1)
MAX_LEN = 96

GENERIC_BEHAVIORAL = [
    "When I was working on my graduation project my task was to lead the team and I organised the work",
    "I learned a lot from that situation and next time I would communicate earlier with my teammates",
    "The result was that we delivered on time and improved the process for the whole team",
]
GENERIC_HR = [
    "I want to grow my career in this company and contribute to the team with my skills",
    "My salary expectation is in a range based on market research but I am open to discuss the package",
    "My weakness is that I sometimes spend too long on details but I am improving by time boxing",
]


def _augment(text: str, rng: random.Random) -> str:
    words = text.split()
    if len(words) > 6 and rng.random() < 0.5:
        start = rng.randrange(0, max(1, len(words) // 2))
        words = words[start: start + rng.randint(6, len(words))]
    words = [w for w in words if rng.random() > 0.15] or words
    if rng.random() < 0.3:
        i = rng.randrange(len(words))
        j = min(len(words), i + 3)
        words[i:j] = reversed(words[i:j])
    return " ".join(words)


def classifier_dataset(seed: int = 0, per_question: int = 40):
    rng = random.Random(seed)
    data = []
    for q in BANK:
        base = [q.text, q.reference, " ".join(p for c in q.concepts for p in c.patterns)]
        if q.topic == "behavioral":
            base += GENERIC_BEHAVIORAL
        if q.topic == "hr":
            base += GENERIC_HR
        for _ in range(per_question):
            src = rng.choice(base)
            data.append((_augment(src, rng), TOPICS.index(q.topic)))
        data.extend((b, TOPICS.index(q.topic)) for b in base)
    rng.shuffle(data)
    return data


def train_classifier(tok: BPETokenizer, epochs: int = 14, seed: int = 0, arch: str = "transformer"):
    torch.manual_seed(seed)
    data = classifier_dataset(seed)
    split = int(0.85 * len(data))
    train, test = data[:split], data[split:]
    if arch == "gru":
        model = GRUClassifier(len(tok), len(TOPICS), pad_id=tok.pad_id)
    elif arch in ("lstm", "rnn"):
        model = RecurrentClassifier(len(tok), len(TOPICS), cell=arch, pad_id=tok.pad_id)
    else:
        model = TopicClassifier(len(tok), len(TOPICS), pad_id=tok.pad_id, **CLF_CONFIG)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    enc = lambda batch: pad_batch([tok.encode(t, MAX_LEN) for t, _ in batch], tok.pad_id, MAX_LEN)
    for _ in range(epochs):
        model.train()
        random.Random(_).shuffle(train)
        for i in range(0, len(train), 64):
            batch = train[i: i + 64]
            logits, _a = model(enc(batch))
            loss = F.cross_entropy(logits, torch.tensor([y for _, y in batch]), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        correct = 0
        for i in range(0, len(test), 128):
            batch = test[i: i + 128]
            pred = model(enc(batch))[0].argmax(-1)
            correct += int((pred == torch.tensor([y for _, y in batch])).sum())
    params = sum(p.numel() for p in model.parameters())
    return model, {"train_samples": len(train), "test_samples": len(test), "test_accuracy": round(correct / len(test), 3), "parameters": params}


def synthetic_answers(rng: random.Random):
    elaboration = (" First, I would start from the requirement. This matters because it changes the trade-off. "
                   "For example, in my project I used it on real data, and I would verify the result by measuring it with a test.")
    for q in BANK:
        other = rng.choice([o for o in BANK if o.topic != q.topic])
        ref_sentences = [s for s in q.reference.split(". ") if s]
        yield q, q.reference
        yield q, q.reference + elaboration
        yield q, ". ".join(ref_sentences[: max(1, len(ref_sentences) // 2)])
        yield q, " ".join(q.reference.split()[: max(5, len(q.reference.split()) // 3)])
        yield q, other.reference
        yield q, other.reference + elaboration
        yield q, " ".join("".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 9))) for _ in range(30))
        yield q, " ".join(p for c in q.concepts for p in c.patterns[:2])
        yield q, q.text
        yield q, "I don't know, I am not sure about this, maybe it is something like that."
        yield q, "Um, basically I guess it is kind of " + q.reference.lower() + " and stuff like that."


def moe_dataset(toolkit, seed: int = 0, random_points: int = 3000):
    from .engine.evaluator import extract_signals, rubric_from_features

    rng = random.Random(seed)
    xs, ys = [], []
    for q, ans in synthetic_answers(rng):
        s = extract_signals(q, ans, toolkit)
        f = {k: getattr(s, k) for k in FEATURES}
        for jitter in (0.0, 0.05, 0.05):
            fj = {k: min(1.0, max(0.0, v + rng.gauss(0, jitter))) for k, v in f.items()}
            r = rubric_from_features(fj)
            xs.append([fj[k] for k in FEATURES])
            ys.append([r[c] / 100 for c in CRITERIA])
    for _ in range(random_points):
        fj = {k: rng.random() for k in FEATURES}
        fj["validity"] = rng.choice([rng.random(), 0.8 + 0.2 * rng.random()])
        r = rubric_from_features(fj)
        xs.append([fj[k] for k in FEATURES])
        ys.append([r[c] / 100 for c in CRITERIA])
    return torch.tensor(xs), torch.tensor(ys)


def train_moe(toolkit, epochs: int = 1500, seed: int = 0, aux_weight: float = 0.01):
    torch.manual_seed(seed)
    x, y = moe_dataset(toolkit, seed)
    perm = torch.randperm(len(x))
    split = int(0.85 * len(x))
    tr, te = perm[:split], perm[split:]
    model = MoEEvaluator()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        pred, probs, mask, _e, _c = model(x[tr])
        loss = F.mse_loss(pred / 100, y[tr]) + aux_weight * load_balancing_loss(probs, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred, probs, mask, _e, _c = model(x[te])
        mae = float((pred - y[te] * 100).abs().mean())
        aux = float(load_balancing_loss(probs, mask))
        util = expert_utilization(mask)
    return model, {"samples": len(x), "test_mae_points": round(mae, 2), "aux_loss": round(aux, 3),
                   "expert_utilization_pct": [round(u, 1) for u in util]}


def train_all(out: Path = ARTIFACTS, verbose: bool = True) -> dict:
    from .engine.toolkit import Toolkit

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = BPETokenizer.train(corpus(), num_merges=800)
    (out / "tokenizer.json").write_text(tok.to_json())
    clf, clf_meta = train_classifier(tok)
    torch.save(clf.state_dict(), out / "topic_classifier.pt")
    if verbose:
        print("topic classifier", clf_meta)
    t1 = time.time()
    gru, gru_meta = train_classifier(tok, arch="gru")
    gru_meta["train_seconds"] = round(time.time() - t1, 1)
    torch.save(gru.state_dict(), out / "gru_classifier.pt")
    if verbose:
        print("gru classifier", gru_meta)
    seq_meta = {"gru": gru_meta}
    for arch in ("rnn", "lstm"):
        t1 = time.time()
        m, m_meta = train_classifier(tok, arch=arch)
        m_meta["train_seconds"] = round(time.time() - t1, 1)
        torch.save(m.state_dict(), out / f"{arch}_classifier.pt")
        seq_meta[arch] = m_meta
        if verbose:
            print(arch, "classifier", m_meta)
    w2v, w2v_meta = train_word2vec(corpus())
    torch.save({"state": w2v.state_dict(), "vocab": w2v.vocab, "dim": w2v.v.embedding_dim}, out / "word2vec.pt")
    if verbose:
        print("word2vec", w2v_meta)
    lm, lm_meta = train_lm(BANK, tok)
    torch.save(lm.state_dict(), out / "tiny_lm.pt")
    if verbose:
        print("tiny lm", {k: v for k, v in lm_meta.items() if k != "loss_curve"})
    toolkit = Toolkit(tok, clf, None, {})
    moe, moe_meta = train_moe(toolkit)
    torch.save(moe.state_dict(), out / "moe_evaluator.pt")
    if verbose:
        print("moe evaluator", moe_meta)
    meta = {"tokenizer": {"vocab_size": len(tok), "merges": len(tok.merges)}, "topic_classifier": clf_meta,
            "gru_classifier": gru_meta, "rnn_classifier": seq_meta["rnn"], "lstm_classifier": seq_meta["lstm"],
            "word2vec": w2v_meta, "tiny_lm": lm_meta, "moe_evaluator": moe_meta, "classifier_config": CLF_CONFIG, "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(train_all(), indent=2))
