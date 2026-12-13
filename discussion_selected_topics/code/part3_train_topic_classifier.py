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
