import torch
import torch.nn.functional as F

from masaar.nn.decoding import beam_search, filtered_probs, greedy, sample
from masaar.nn.inference import TinyCausalLM, generate, kv_cache_bytes, linear_weight_bytes, quantize_int8
from masaar.nn.lora import LoRALinear, apply_lora, count_parameters
from masaar.nn.rnn import GRUClassifier
from masaar.nn.moe import MoEEvaluator, MoELayer, expert_utilization, load_balancing_loss
from masaar.nn.tokenizer import BPETokenizer
from masaar.nn.transformer import MultiHeadAttention, PositionalEncoding, TopicClassifier, scaled_dot_product_attention


def test_bpe_learns_merges_and_roundtrips():
    tok = BPETokenizer.train(["the model learns the weights", "the model predicts"] * 5, num_merges=30)
    assert len(tok.merges) > 0
    assert "model</w>" in tok.tokenize("model")
    assert tok.decode(tok.encode("the model")) == "the model"
    assert tok.tokens_per_word("qzxv wpqk") > tok.tokens_per_word("the model")


def test_bpe_serialisation():
    tok = BPETokenizer.train(["hello world hello"] * 3, num_merges=10)
    again = BPETokenizer.from_json(tok.to_json())
    assert again.encode("hello world") == tok.encode("hello world")


def test_attention_matches_pytorch():
    q, k, v = torch.randn(3, 2, 4, 6, 8).unbind(0)
    ours, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v), atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 6), atol=1e-5)


def test_causal_mask_blocks_future():
    mha = MultiHeadAttention(16, 4)
    _, w, _ = mha(torch.randn(1, 5, 16), causal=True)
    assert torch.all(w[0, :, 0, 1:] == 0)


def test_gqa_and_mqa_shapes():
    for kv in (4, 2, 1):
        mha = MultiHeadAttention(32, 4, n_kv_heads=kv)
        out, w, present = mha(torch.randn(2, 7, 32), use_cache=True)
        assert out.shape == (2, 7, 32) and w.shape == (2, 4, 7, 7)
        assert present[0].shape == (2, kv, 7, 8)


def test_positional_encoding_values():
    pe = PositionalEncoding(8, 10).pe[0]
    assert torch.allclose(pe[0, 0::2], torch.zeros(4)) and torch.allclose(pe[0, 1::2], torch.ones(4))


def test_topic_classifier_ignores_padding():
    torch.manual_seed(0)
    m = TopicClassifier(50, 3, d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0).eval()
    a = m(torch.tensor([[5, 6, 7]]))[0]
    b = m(torch.tensor([[5, 6, 7, 0, 0]]))[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_moe_top_k_routing_and_aux_loss():
    layer = MoELayer(8, 3, n_experts=4, k=2)
    y, probs, mask, expert_out, combine = layer(torch.randn(32, 8))
    assert y.shape == (32, 3) and expert_out.shape == (32, 4, 3)
    assert torch.all(mask.sum(-1) == 2)
    assert torch.allclose(combine.sum(-1), torch.ones(32), atol=1e-5)
    assert torch.all((combine > 0) == (mask > 0))
    uniform = torch.full((8, 4), 0.25)
    balanced = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]] * 4, dtype=torch.float)
    assert abs(float(load_balancing_loss(uniform, balanced)) - 1.0) < 1e-5
    collapsed = torch.tensor([[0.9, 0.1, 0, 0]] * 8)
    assert float(load_balancing_loss(collapsed, torch.tensor([[1, 1, 0, 0]] * 8, dtype=torch.float))) > 1.0
    assert abs(sum(expert_utilization(mask)) - 100) < 1e-3


def test_moe_evaluator_experts_see_their_feature_groups():
    m = MoEEvaluator()
    masks = [e.input_mask for e in m.moe.experts]
    assert all(mk.sum() >= 4 for mk in masks) and not all(torch.equal(masks[0], mk) for mk in masks[1:])
    scores, *_ = m(torch.rand(5, 12))
    assert scores.shape == (5, 6) and torch.all((scores >= 0) & (scores <= 100))


def test_decoding_filters():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert greedy(logits) == 0
    assert (filtered_probs(logits, top_k=2) > 0).sum() == 2
    assert (filtered_probs(logits, top_p=0.5) > 0).sum() == 1
    cold, hot = filtered_probs(logits, 0.2), filtered_probs(logits, 5.0)
    assert cold[0] > 0.99 and hot[0] < 0.4
    assert sample(logits, temperature=0) == 0
    g = torch.Generator().manual_seed(0)
    assert {sample(logits, 1.0, top_k=2, generator=g) for _ in range(200)} <= {0, 1}


def test_lora_starts_identical_and_trains_few_params():
    base = torch.nn.Linear(16, 16)
    lora = LoRALinear(base, r=2)
    x = torch.randn(3, 16)
    assert torch.allclose(lora(x), base(x))
    m = TopicClassifier(40, 3, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    total_before = sum(p.numel() for p in m.parameters())
    apply_lora(m.encoder, ("w_q", "w_v"), r=2)
    trainable, total = count_parameters(m)
    assert 0 < trainable < 0.2 * total_before
    lora.B.data.normal_()
    out = lora(x)
    lora.merge()
    assert torch.allclose(lora(x), out, atol=1e-5)


def test_kv_cache_matches_full_recompute():
    torch.manual_seed(0)
    m = TinyCausalLM(vocab_size=50, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2).eval()
    a, _ = generate(m, [1, 2, 3], 20, use_cache=False)
    b, _ = generate(m, [1, 2, 3], 20, use_cache=True)
    assert a == b


def test_kv_memory_and_quantisation():
    assert kv_cache_bytes(32, 32, 128, 1024) == 8 * kv_cache_bytes(32, 4, 128, 1024)
    torch.manual_seed(0)
    m = TopicClassifier(60, 4, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0).eval()
    q = quantize_int8(m)
    assert linear_weight_bytes(q) < 0.3 * linear_weight_bytes(m)
    ids = torch.randint(1, 60, (8, 10))
    assert torch.allclose(m(ids)[0], q(ids)[0], atol=0.05)


def test_gru_from_scratch_ignores_padding_and_gates_are_valid():
    torch.manual_seed(0)
    m = GRUClassifier(30, 4, d_embed=8, d_hidden=8).eval()
    a, gates = m(torch.tensor([[3, 4, 5]]))
    b, _ = m(torch.tensor([[3, 4, 5, 0, 0]]))
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.all((gates >= 0) & (gates <= 1))


def test_lstm_and_rnn_cells_ignore_padding():
    from masaar.nn.rnn import RecurrentClassifier
    for cell in ("lstm", "rnn"):
        torch.manual_seed(0)
        m = RecurrentClassifier(30, 4, cell=cell, d_embed=8, d_hidden=8).eval()
        a, _ = m(torch.tensor([[3, 4, 5]]))
        b, _ = m(torch.tensor([[3, 4, 5, 0, 0]]))
        assert torch.allclose(a, b, atol=1e-6)


def test_word2vec_learns_cooccurrence():
    from masaar.nn.word2vec import train_word2vec
    texts = ["the cat sat on the mat", "the dog sat on the rug", "sql join table key", "sql join query key"] * 30
    m, meta = train_word2vec(texts, dim=16, epochs=30, min_count=1)
    near = [w for w, _ in m.most_similar("join", 3)]
    assert "sql" in near or "key" in near
    assert meta["vocab"] == len(m.vocab)


def test_beam_search_finds_higher_probability_than_greedy():
    table = {(): [0.6, 0.4, 0.0], (0,): [0.34, 0.33, 0.33], (1,): [0.0, 0.0, 1.0]}

    def next_logits(seq):
        key = tuple(seq[:1]) if seq else ()
        p = torch.tensor(table.get(key, [1 / 3] * 3)) + 1e-9
        return p.log()
    greedy_seq, greedy_score = beam_search(next_logits, [], beams=1, steps=2, length_penalty=0.0)[0]
    beam_seq, beam_score = beam_search(next_logits, [], beams=3, steps=2, length_penalty=0.0)[0]
    assert greedy_seq == [0, 0] and beam_seq == [1, 2] and beam_score > greedy_score


def test_magnitude_pruning():
    from masaar.nn.inference import magnitude_prune, sparsity
    torch.manual_seed(0)
    m = TopicClassifier(40, 3, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    assert sparsity(m) < 0.01
    pm = magnitude_prune(m, 0.6)
    assert 0.55 < sparsity(pm) < 0.65
    assert sparsity(m) < 0.01


def test_tiny_lm_perplexity_improves(toolkit):
    meta = toolkit.meta["tiny_lm"]
    assert meta["val_perplexity"] < meta["val_perplexity_before"]
    from masaar.nn.lm import next_logits_fn
    out = beam_search(next_logits_fn(toolkit.extra["lm"]), toolkit.tokenizer.encode("how would you"), beams=2, steps=5)
    assert len(out[0][0]) > 3


def test_training_optimisations_are_exact_and_checkpointing_saves_activations(toolkit):
    import random

    import torch

    from masaar.nn import training_opts as T
    from masaar.nn.inference import TinyCausalLM
    from masaar.nn.lm import LM_CONFIG, lm_corpus
    from masaar.question_bank import BANK

    train_s, val_s, _ = lm_corpus(BANK, toolkit.tokenizer)
    x, y = T.make_batch(train_s, random.Random(0), 16)
    assert torch.equal(y[:, :-1], x[:, 1:])
    torch.manual_seed(0)
    model = TinyCausalLM(vocab_size=len(toolkit.tokenizer), **LM_CONFIG)
    big = T.grad_of_big_batch(model, x, y)
    for k in (2, 4):
        assert torch.allclose(big, T.grad_of_accumulated(model, x, y, k), atol=1e-6, rtol=1e-4)
    assert torch.allclose(big, T.grad_of_big_batch(model, x, y, checkpointing=True), atol=1e-6, rtol=1e-4)
    assert T.saved_activation_bytes(model, x, y, True) < 0.6 * T.saved_activation_bytes(model, x, y, False)
    assert not torch.allclose(big, T.grad_of_accumulated(model, x[:8], y[:8], 1), atol=1e-6)
    res = T.train(model, train_s, val_s, steps=3, batch=16, accum=2, eval_every=3)
    assert res["val_perplexity"] > 1 and res["best_step"] == 3
