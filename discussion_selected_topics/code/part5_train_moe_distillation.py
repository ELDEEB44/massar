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
