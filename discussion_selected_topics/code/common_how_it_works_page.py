def stage(n: int, **fmt) -> None:
    lec, en_t, ar_t, en_d, ar_d = STAGES[n]
    c = STAGE_COLOR[n - 1]
    title, desc = (ar_t, ar_d) if AR else (en_t, en_d)
    ui(f'<div class="stage" style="--sc:{c};--sn:{on_colour(c)};--st:{c}1A;--sx:{readable(c, mix(c, PAPER, .10))}"><div class="stage-n">{n}</div><div><div class="stage-t">{esc(title)}'
       f'<span class="stage-l">{esc(t("lecture"))} {esc(lec)}</span></div><div class="stage-d">{esc(desc.format(**fmt))}</div></div></div>')


def kv(items) -> None:
    ui('<div class="kv">' + "".join(f'<div><b>{v}</b><span>{esc(l)}</span></div>' for v, l in items) + "</div>")


@torch.no_grad()
def seq_probs(model, text: str) -> dict:
    ids = torch.tensor([toolkit.tokenizer.encode(text, 96) or [toolkit.tokenizer.pad_id]])
    logits, _ = model(ids)
    p = torch.softmax(logits[0], -1)
    from masaar.question_bank import TOPICS
    return {tp: float(p[i]) for i, tp in enumerate(TOPICS)}


def page_hood() -> None:
    ui(f'<div class="page-title">{esc(t("hood_title"))}</div><div class="note">{esc(t("hood_note"))}</div>')
    options = {}
    if ss.iv and ss.iv["history"]:
        for h in ss.iv["history"]:
            options[t("hood_yours", n=h["number"])] = (h["question_id"].split("~")[0], h["answer"])
    options[t("hood_sample")] = SAMPLE
    choice = st.selectbox(t("hood_pick"), list(options))
    qid, default_answer = options[choice]
    question = BY_ID.get(qid, BY_ID[SAMPLE[0]])
    answer = st.text_area(t("hood_edit"), default_answer, height=130, key=f"uth_{choice}")
    ui(f'<div class="fine ltr">{esc(question.text)}</div>')
    ev = evaluate(question, answer, toolkit)
    meta = toolkit.meta

    stage(1, m=len(toolkit.tokenizer.merges))
    toks = toolkit.tokenizer.tokenize(answer)
    tint = ["#ECEBE6", "#DDF3EA", "#ECE8FF", "#FFEFD0", "#FFE3EC", "#DDF4F8"]
    word_i, chips = 0, []
    for tok in toks[:90]:
        chips.append(f'<span style="--tb:{tint[word_i % 6]}">{esc(tok.replace("</w>", ""))}</span>')
        if tok.endswith("</w>"):
            word_i += 1
    ui('<div class="tokens">' + "".join(chips) + ("…" if len(toks) > 90 else "") + "</div>")
    kv([(ev["signals"]["words"], "words"), (len(toks), "tokens"), (f'{ev["signals"]["tokens_per_word"]:.2f}', "tokens / word"),
        (len(toolkit.tokenizer), "vocabulary")])

    w2v = toolkit.extra["word2vec"]
    wm = meta.get("word2vec", {})
    stage(2, v=wm.get("vocab", 0), d=wm.get("dim", 0))
    present = [w for w in dict.fromkeys(w2v_words(answer)) if w in w2v.index and len(w) > 3]
    if present:
        w1, w2 = st.columns([1, 1.4], gap="large")
        with w1:
            prefer = [w for w in present if any(w in c.lower() for c in ev["covered_concepts"])] or present
            word = st.selectbox("Word", present, index=present.index(prefer[0]), key="uth_w2v")
            neigh = w2v.most_similar(word, 8)
            ui("".join(f'<div class="trail ltr"><b style="color:{readable("#12A07A", CARD)}">{s_:.2f}</b> &nbsp; {esc(w)}</div>' for w, s_ in neigh))
        with w2:
            pick = [word] + [w for w, _ in neigh] + [w for x in present[:4] if x != word for w, _ in w2v.most_similar(x, 3)]
            pick = list(dict.fromkeys(pick))[:24]
            with torch.no_grad():
                e = torch.nn.functional.normalize(w2v.v.weight[[w2v.index[w] for w in pick]], dim=-1)
                e = e - e.mean(0)
                _, _, v = torch.linalg.svd(e, full_matrices=False)
                xy = (e @ v[:2].T).numpy()
            colors = ["#D0306B" if w == word else ("#12A07A" if w in dict(neigh) else "#E0A000") for w in pick]
            fig = go.Figure(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=pick, textposition="top center",
                                       marker=dict(size=[16 if w == word else 10 for w in pick], color=colors, line=dict(color="#fff", width=1.5))))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            plot(fig, "uth_w2v_plot", 320)
    else:
        ui('<div class="note">—</div>')

    stage(3)
    names = ["RNN", "LSTM", "GRU", "Transformer"]
    keys = ["rnn_classifier", "lstm_classifier", "gru_classifier", "topic_classifier"]
    accs = [100 * meta.get(k, {}).get("test_accuracy", 0) for k in keys]
    params = [meta.get(k, {}).get("parameters", 0) for k in keys]
    s1, s2 = st.columns([1, 1.1], gap="large")
    with s1:
        fig = go.Figure(go.Bar(x=names, y=accs, marker_color=["#8A8E98", "#0E8FA3", "#E0A000", "#6B4EFF"],
                               text=[f"{a:.1f}%<br><span style='font-size:10px'>{p_ / 1000:.0f}k params</span>" for a, p_ in zip(accs, params)],
                               textposition="outside"))
        fig.update_yaxes(range=[min(accs) - 15, 102], title="held-out accuracy %")
        plot(fig, "uth_seq_models", 300)
    with s2:
        models = {"RNN": toolkit.extra["rnn"], "LSTM": toolkit.extra["lstm"], "GRU": toolkit.gru}
        probs = {n_: seq_probs(m_, answer) for n_, m_ in models.items()}
        probs["Transformer"] = toolkit.topic_probs(answer)
        rows = ""
        for n_ in names:
            top = max(probs[n_], key=probs[n_].get)
            right = top == question.topic
            rows += (f'<tr><td><b>{n_}</b></td><td>{esc(topic_label(top))}</td><td style="text-align:end;color:{GOOD if right else WEAK}">'
                     f'<b>{probs[n_][top]:.2f}</b> {"✓" if right else "✗"}</td></tr>')
        ui(f'<div class="panel"><div class="m-label">Predicted topic for this answer · correct: {esc(topic_label(question.topic))}</div>'
           f'<table style="width:100%;font-size:.9rem;line-height:2">{rows}</table></div>')
    tokens, attn = toolkit.attention(answer, 20)
    a1, a2, _ = st.columns([1, 1, 3])
    layer = a1.selectbox("Layer", list(range(1, len(attn) + 1)), key="uth_layer") - 1
    head = a2.selectbox("Head", list(range(1, attn[0].shape[0] + 1)), key="uth_head") - 1
    labels = [f"{i}·{x.replace('</w>', '')}" for i, x in enumerate(tokens)]
    fig = go.Figure(go.Heatmap(z=attn[layer][head].numpy(), x=labels, y=labels, colorscale=[[0, "#FFFFFF"], [0.5, "#B7A9FF"], [1, "#6B4EFF"]],
                               showscale=False, hovertemplate="%{y} → %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-50)
    plot(fig, "uth_attn", 360)

    stage(4, e=toolkit.embedder.name)
    emb = toolkit.embedder
    e1, e2 = st.columns([1, 1.3], gap="large")
    with e1:
        kv([(f"{emb.similarity(answer, question.reference):.2f}", "cos(answer, model answer)"), (f"{emb.similarity(answer, question.text):.2f}", "cos(answer, question)")])
    with e2:
        vecs = emb.embed([answer] + [q.text + " " + q.reference for q in BANK])
        sims = vecs[1:] @ vecs[0]
        ui("".join(f'<div class="trail ltr"><b style="color:{readable("#12A07A", CARD)}">{sims[i]:.2f}</b> &nbsp; {esc(BANK[i].text)}</div>' for i in sims.argsort()[::-1][:3]))

    stage(5)
    r1, r2 = st.columns([1, 1.25], gap="large")
    with r1:
        ui(f'<div class="panel"><div class="m-score" style="color:{pen(ev["overall"])}">{ev["overall"]:.0f}</div>'
           f'<div class="m-out ltr">overall = 0.25·technical + 0.15·each other criterion</div>{marks(ev)}</div>')
        ui(f'<div class="detail-label">✓</div><div class="ltr">{"".join(f"<mark style=--hl:#BFEBDD>{esc(c)}</mark> " for c in ev["covered_concepts"]) or "—"}</div>'
           f'<div class="detail-label">✗</div><div class="ltr">{"".join(f"<mark style=--hl:#FFC9B3>{esc(c)}</mark> " for c in ev["missing_concepts"]) or "—"}</div>')
    with r2:
        ui(f'<div class="panel ltr answer-hl" style="font-size:.92rem">{highlight(answer, ev.get("matched_terms"))}</div>')
        ui("".join(f'<div class="formula"><b style="color:{readable(CRIT_COLOR[c], PAPER)}">{CRITERION_LABEL[c]} {ev[c]:.0f}</b> = {esc(f)}<br>'
                   f'<span style="color:var(--pencil)">{esc(RUBRIC[c])}</span></div>' for c, f in ev["explain"].items()))

    moe = ev["moe"]
    stage(6, mae=meta.get("moe_evaluator", {}).get("test_mae_points", 0))
    m1, m2 = st.columns([1, 1.25], gap="large")
    with m1:
        ui('<div class="panel">' + marks(moe["router"], keys=EXPERT_NAMES, names={e: expert_label(e) + (" ✓" if e in moe["selected"] else "") for e in EXPERT_NAMES},
                                         colors=EXPERT_COLOR, bars=True, scale=1.0) + "</div>")
        kv([(f'{moe["overall"]:.0f}', "MoE"), (f'{ev["overall"]:.0f}', "rubric"), (f'{moe["agreement_mae"]:.1f}', "mean gap")])
    with m2:
        st.dataframe([{"Expert": expert_label(e), "w": moe["weights"][e], **{CRITERION_LABEL[c][:11]: v for c, v in moe["experts"][e].items()}} for e in EXPERT_NAMES],
                     hide_index=True, width="stretch")
        saved = [d["details"]["signals"] for d in store.answered(300) if d["details"].get("signals")]
        if len(saved) >= 4:
            x = torch.tensor([[sg[f] for f in FEATURES] for sg in saved], dtype=torch.float32)
            with torch.no_grad():
                _, p_, mk, _, _ = toolkit.moe(x)
            util = expert_utilization(mk)
            fig = go.Figure(go.Bar(x=[expert_label(e) for e in EXPERT_NAMES], y=util, marker_color=[EXPERT_COLOR[e] for e in EXPERT_NAMES],
                                   text=[f"{u:.0f}%" for u in util], textposition="outside"))
            fig.update_yaxes(range=[0, max(util) * 1.3], showticklabels=False, showgrid=False)
            plot(fig, "uth_util", 170)
            ui(f'<div class="fine">{len(saved)} saved answers · load-balancing loss {float(load_balancing_loss(p_, mk)):.2f} (1.00 = even)</div>')

    stage(7)
    pool = [q for q in candidates(question.role or "Data Analyst", "Technical" if question.kind == "technical" else "Behavioral") if q.id != question.id]
    dec = decide(ev, question.difficulty, True, False)
    logits = candidate_logits(pool, dec.difficulty, {question.topic}, question.topic, dec.action)
    d1, d2, d3, d4 = st.columns(4)
    temp = d1.slider(t("temperature"), 0.05, 2.0, 0.7, 0.05, key="uth_t")
    topk = d2.slider("Top-k", 0, len(pool), 3, key="uth_k")
    topp = d3.slider("Top-p", 0.1, 1.0, 0.9, 0.05, key="uth_p")
    votes = d4.slider(t("votes"), 1, 15, 5, 2, key="uth_v")
    probs_ = filtered_probs(logits, temp, topk, topp)
    gen = torch.Generator().manual_seed(0)
    draws = [sample(logits, temp, topk, topp, gen) for _ in range(votes)]
    winner = self_consistent(draws)
    fig = go.Figure(go.Bar(y=[f"{q.difficulty} · {q.text[:40]}…" for q in pool], x=probs_.tolist(), orientation="h",
                           marker_color=["#F2560F" if i == winner else "#D9D3FA" for i in range(len(pool))],
                           text=[f"{p:.2f} · {draws.count(i)} votes" if draws.count(i) else f"{p:.2f}" for i, p in enumerate(probs_.tolist())],
                           textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%")
    plot(fig, "uth_dec", 60 + 34 * len(pool))
    ui(f'<div class="fine">{esc(dec.reason_ar if AR else dec.reason)} · self-consistency picked: <b>{esc(pool[winner].text)}</b></div>')

    lm_meta = meta.get("tiny_lm", {})
    stage(8, p=f'{lm_meta.get("parameters", 0):,}', b=lm_meta.get("val_perplexity_before", "?"), a=lm_meta.get("val_perplexity", "?"), s=lm_meta.get("best_step", "?"))
    l1, l2 = st.columns([1, 1.2], gap="large")
    with l1:
        curve = lm_meta.get("curve", [])
        if curve:
            fig = go.Figure()
            fig.add_scatter(x=[c[0] for c in curve], y=[c[1] for c in curve], name="train", line=dict(color="#6B4EFF", width=2))
            fig.add_scatter(x=[c[0] for c in curve], y=[c[2] for c in curve], name="held-out", line=dict(color="#D0306B", width=2))
            fig.add_vline(x=lm_meta.get("best_step", 0), line_dash="dash", line_color="#12A07A")
            fig.update_yaxes(type="log", title="perplexity")
            fig.update_xaxes(title="training step")
            fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
            plot(fig, "uth_lm_curve", 280, legend=True)
        ui(f'<div class="fine">Dashed line: early-stopping checkpoint (lowest held-out perplexity). '
           f'Train perplexity {lm_meta.get("train_perplexity")} vs held-out {lm_meta.get("val_perplexity")}: '
           f'{lm_meta.get("train_tokens", 0):,} training tokens is far too little for a language model, which is why big models need big data.</div>')
    with l2:
        prompt_text = st.text_input("Prompt", "how would you", key="uth_lm_prompt")
        lm = toolkit.extra["lm"]
        f_ = next_logits_fn(lm)
        tok = toolkit.tokenizer
        ids = tok.encode(prompt_text) or [tok.vocab["<cls>"]]
        eos = tok.vocab["<cls>"]
        greedy_out = beam_search(f_, ids, beams=1, steps=18, eos=eos)[0][0]
        beam_out = beam_search(f_, ids, beams=4, steps=18, eos=eos)[0][0]
        g = torch.Generator().manual_seed(int(st.number_input("Sampling seed", 0, 999, 7, key="uth_lm_seed")))
        samp = list(ids)
        for _ in range(18):
            nxt = sample(f_(samp), 0.9, 0, 0.9, g)
            samp.append(nxt)
            if nxt == eos:
                break
        for label, out_ids, c in (("Greedy", greedy_out, "#6B4EFF"), ("Beam search · 4 beams", beam_out, "#E0A000"), ("Top-p sampling · T 0.9, p 0.9", samp, "#F2560F")):
            text = tok.decode([i for i in out_ids if i != eos])
            ui(f'<div class="trail ltr"><b style="color:{readable(c, PAPER)}">{label}</b><br>{esc(text)}</div>')

    stage(9)
    p1, p2 = st.columns([1, 1.6], gap="large")
    with p1:
        shot = st.radio("Prompt", ["Zero-shot", "Few-shot"], index=1, key="uth_shot", horizontal=True)
        budget = st.slider("Context budget (tokens)", 200, 2000, 1200, 50, key="uth_budget")
        hist = ss.iv["history"] if ss.iv else []
        cfg = ss.iv["config"] if ss.iv else {"role": question.role or "Data Analyst", "level": "Junior", "kind": "Technical"}
        prompt = build_question_prompt(cfg, hist, dec.difficulty, shot == "Few-shot", toolkit.tokenizer, budget)
        s_ = prompt["stats"]
        kv([(s_["tokens"], f'/ {s_["budget"]} tokens'), (s_["turns_included"], "turns kept"), (s_["turns_dropped"], "turns dropped")])
        ui(f'<div class="fine">{esc(provider.label)}</div>')
    with p2:
        st.code("SYSTEM:\n" + prompt["system"] + "\n\nUSER:\n" + prompt["messages"][0]["content"], language="text", wrap_lines=True)

    stage(10)
    k1, k2 = st.columns([1, 1.2], gap="large")
    with k1:
        kv_heads = st.radio("Attention", ["MHA · 8 KV heads", "GQA · 2 KV heads", "MQA · 1 KV head"], index=1, key="uth_kvh", horizontal=True)
        steps = st.slider("Tokens to generate", 32, 256, 128, 32, key="uth_steps")
        if st.button("▶ Run generation", key="uth_run"):
            n_kv = int(kv_heads.split("·")[1].split()[0])
            torch.manual_seed(0)
            lm_ = TinyCausalLM(vocab_size=len(toolkit.tokenizer), d_model=64, n_heads=8, n_kv_heads=n_kv, n_layers=3).eval()
            prompt_ids = toolkit.tokenizer.encode(answer, 32) or [1]
            a, ta = generate(lm_, prompt_ids, steps, use_cache=False)
            b, tb = generate(lm_, prompt_ids, steps, use_cache=True)
            ss.kv_result = {"same": a == b, "no_cache": ta, "cache": tb, "heads": kv_heads, "steps": steps}
        r = ss.get("kv_result")
        if r:
            kv([(f'{r["no_cache"] * 1000:.0f} ms', "no cache"), (f'{r["cache"] * 1000:.0f} ms', "KV cache"), (f'{r["no_cache"] / max(r["cache"], 1e-9):.1f}×', "faster")])
            ui(f'<div class="fine">{r["steps"]} tokens, {esc(r["heads"])}. Identical output: {"✓" if r["same"] else "✗"}.</div>')
        seq = st.select_slider("Context length", [512, 2048, 8192, 32768], value=8192, key="uth_seq")
        mem = [kv_cache_bytes(32, h, 128, seq) / 2**30 for h in (32, 8, 1)]
        fig = go.Figure(go.Bar(y=["MHA · 32", "GQA · 8", "MQA · 1"], x=mem, orientation="h", marker_color=["#6B4EFF", "#E0A000", "#12A07A"],
                               text=[f"{v:.2f} GB" for v in mem], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="KV cache GB (32 layers, head 128, FP16)", range=[0, max(mem) * 1.3])
        plot(fig, "uth_kvmem", 190)
    with k2:
        texts = [q.text + " " + q.reference for q in BANK]
        ids_b = pad_batch([toolkit.tokenizer.encode(x, 96) for x in texts], toolkit.tokenizer.pad_id, 96)
        with torch.no_grad():
            p_fp = toolkit.classifier(ids_b)[0].softmax(-1)
            qclf = quantize_int8(toolkit.classifier)
            p_q = qclf(ids_b)[0].softmax(-1)
        agree_q = float((p_fp.argmax(-1) == p_q.argmax(-1)).float().mean())
        ui('<div class="m-label">INT8 quantisation</div>')
        kv([(f"{linear_weight_bytes(toolkit.classifier) / 1024:.0f}→{linear_weight_bytes(qclf) / 1024:.0f} KB", "weights"),
            (f"{100 * agree_q:.0f}%", "same prediction"), (f"{float((p_fp - p_q).abs().max()):.3f}", "max prob change")])
        ui('<div class="m-label" style="margin-top:.8rem">Magnitude pruning</div>')
        amounts = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
        agree = []
        for a_ in amounts:
            pm = magnitude_prune(toolkit.classifier, a_)
            with torch.no_grad():
                agree.append(100 * float((pm(ids_b)[0].argmax(-1) == p_fp.argmax(-1)).float().mean()))
        fig = go.Figure(go.Scatter(x=[int(100 * a_) for a_ in amounts], y=agree, mode="lines+markers", line=dict(color="#D0306B", width=3),
                                   marker=dict(size=9), hovertemplate="%{x}% weights removed: %{y:.0f}% same<extra></extra>"))
        fig.update_xaxes(title="% of weights set to zero")
        fig.update_yaxes(title="same prediction %", range=[0, 105])
        plot(fig, "uth_prune", 220)
        ui(f'<div class="fine">Measured on the {len(texts)} bank questions. Sparsity at 70 %: {100 * sparsity(magnitude_prune(toolkit.classifier, 0.7)):.0f}% of linear weights are zero.</div>')

    stage(11)
    rank = st.radio("Rank r", [1, 2, 4, 8], index=2, key="uth_rank", horizontal=True)
    if st.button("▶ Fine-tune with LoRA (~10 s)", key="uth_lora"):
        from masaar.nn.lora_demo import run_lora_demo
        with st.spinner("LoRA…"):
            ss.lora_result = run_lora_demo(toolkit, rank=rank)
    r = ss.get("lora_result")
    if r:
        kv([(f'{r["trainable_pct"]}%', f'{r["trainable_params"]:,} / {r["total_params"]:,} params trained'),
            (f'{100 * r["accuracy_before"]:.0f}% → {100 * r["accuracy_after"]:.0f}%', f'accuracy (chance {100 * r["chance"]:.1f}%)'),
            (f'{r["train_seconds"]} s', f'rank {r["rank"]}')])
