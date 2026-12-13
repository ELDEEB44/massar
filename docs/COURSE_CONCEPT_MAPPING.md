# Course concept mapping — AIE417 Selected Topics in AI

Every concept links to the file that implements it and to where it appears in the product. On the **How it works / كيف يعمل** page each stage is labelled with its lecture.

Status: **Implemented** = working code used when marking interviews · **Demonstrated** = working code run live on the How it works page · **Optional** = works when an external service or package is configured · **Theoretical** = not implemented.

## Project plan vs delivery

| Lecture | Planned use | Delivered | Where |
|---|---|---|---|
| L1 – Introduction to LLMs | Prompt design, question generation, answer evaluation | Zero/few-shot prompts, context budget, JSON schema validation, LLM question provider with fallback; grounded answer evaluation | `engine/prompts.py`, `engine/providers.py`, `engine/evaluator.py` |
| L2 – Embeddings & Sequential Models | Represent answers, compare them with required skills | BPE tokenizer, **Word2Vec skip-gram** trained from scratch, sentence embeddings + cosine similarity, embedding retrieval, **vanilla RNN, LSTM and GRU from scratch** compared with the Transformer | `nn/tokenizer.py`, `nn/word2vec.py`, `engine/embeddings.py`, `nn/rnn.py` |
| L3 – Transformers | Simplified Transformer from scratch in PyTorch | Full encoder (PE, QKV, scaled dot-product, multi-head, FFN, residual, LayerNorm), trained to recognise answer topic; feeds the relevance mark | `nn/transformer.py`, `training.py` |
| L4 – Text Generation | Question generation, difficulty control | Greedy, temperature, top-k, top-p used to pick the next question; **beam search**; adaptive difficulty and follow-ups; a tiny LM that actually generates text | `nn/decoding.py`, `engine/adaptive.py`, `nn/lm.py` |
| L5 – Training LLMs | Fine-tuning and LoRA | **Pre-training a tiny LM** on next-token prediction with perplexity and **early stopping**; models trained from scratch; LoRA adapters (≈2 % of parameters, 23 % → 96 % on a new task) | `nn/lm.py`, `training.py`, `nn/lora.py` |
| L6 – Optimizing LLMs | Mixture of Experts, efficiency | MoE evaluation panel (4 experts, top-2 router, load-balancing loss, trained by **distillation** from the rubric); KV cache; MHA/GQA/MQA; INT8 quantisation; **magnitude pruning** | `nn/moe.py`, `nn/inference.py` |
| L7 – Self study | Reasoning, self-consistency | **Self-consistency** (majority vote over sampled choices) when picking the next question | `engine/adaptive.py` |

## Added product features and how they relate to the course

| Feature | Course relation | Implementation |
|---|---|---|
| 7/14-day personal study mission | L7 – reasoning-style plan ordering and L2-compatible weak-area matching | `engine/study_plan.py`, SQL persistence |
| Free-resource matching | L2 – existing topic/embedding style; currently transparent Pydantic/topic matching | `resources.py`, `data/resources.json` |
| Rubric/MoE agreement confidence | L6 – interprets MoE as a second opinion, not an override | `engine/report.py` |
| Interview presets and streaks | General engineering / product | `app.py`, SQL interview history |

## Detail by lecture

### L1 — Introduction to LLMs
| Concept | Implementation | Role in Masaar | Status |
|---|---|---|---|
| System prompt + task + output schema | `SYSTEM`, `build_question_prompt` | Requests the next question from an LLM | Implemented (LLM call Optional) |
| Zero-shot vs few-shot prompting | `build_question_prompt(few_shot=...)` | Few-shot used for generation; both shown side by side | Implemented |
| Context window budgeting | `build_question_prompt(context_budget=...)` | Keeps newest turns within a token budget, reports dropped turns | Implemented |
| Structured output validation | `GeneratedQuestion` (Pydantic), `parse_json` | Invalid / off-schema / repeated questions fall back to the bank | Implemented |
| Provider abstraction | `QuestionProvider`, `BankProvider`, `LLMProvider` | Offline by default; Anthropic Messages API when `ANTHROPIC_API_KEY` is set | Implemented (LLM Optional) |
| Answer evaluation | `evaluator.py` | Six criteria, evidence sentences, formulas stored with every mark | Implemented |

### L2 — Embeddings & sequential models
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Byte-pair encoding | `BPETokenizer` (train, encode, decode) | Feeds every model; tokens-per-word detects gibberish | Implemented |
| Token embeddings | `nn.Embedding` in the Transformer and GRU | Input layer | Implemented |
| Sentence embeddings, cosine similarity | `SubwordTfidfEmbedder` / `SentenceTransformerEmbedder` | Similarity to the model answer and the question | Implemented (Sentence-Transformers Optional) |
| Retrieval with embeddings | How it works, stage 3 | Closest bank questions to an answer | Demonstrated |
| Word2Vec skip-gram with negative sampling | `SkipGram`, `train_word2vec` | 747-word vocabulary from the bank; nearest neighbours and a 2-D projection of any word in your answer | Demonstrated |
| Recurrent models: vanilla RNN, LSTM (input/forget/output gates, cell state), GRU (update/reset gates) | `VanillaRNNCell`, `LSTMCell`, `GRUCell`, `RecurrentClassifier`, `GRUClassifier` | Same task as the Transformer, held-out accuracy: RNN 85.2 %, GRU 93.3 %, LSTM 93.8 %, Transformer 97.9 % | Demonstrated |

### L3 — Transformers
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Sinusoidal positional encoding | `PositionalEncoding` | Position information | Implemented |
| Q, K, V projections; scaled dot-product attention | `MultiHeadAttention`, `scaled_dot_product_attention` (matches `torch.nn.functional`) | Every attention layer; heat-map per layer/head | Implemented |
| Multi-head attention, masks (padding, causal) | `MultiHeadAttention` | Encoder and decoder | Implemented |
| Feed-forward, residual connections, LayerNorm | `FeedForward`, `TransformerBlock` (pre-LN) | Every block | Implemented |
| Encoder + classification head, trained from scratch | `TopicClassifier`, `training.py` | Topic confidence → relevance and technical marks | Implemented |

### L4 — Text generation
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Next-token prediction, autoregressive loop | `TinyCausalLM`, `generate` | KV-cache demo | Demonstrated |
| Greedy, temperature, top-k, top-p | `greedy`, `filtered_probs`, `sample` | The next interview question is sampled from scored candidates; user can tune it in setup | Implemented |
| Beam search (log-prob sum, length penalty) | `beam_search` | Compared with greedy and nucleus sampling on the tiny LM | Demonstrated |
| Difficulty control | `decide`, `candidate_logits` | Harder / same / follow-up / easier / ask again | Implemented |

### L5 — Training LLMs
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Training loop, cross-entropy, AdamW, held-out evaluation | `training.py` | Trains every model in the app (~4 min on CPU) | Implemented |
| Pre-training with next-token prediction, perplexity, overfitting, early stopping | `train_lm`, `perplexity` in `nn/lm.py` | 210k-parameter decoder: held-out perplexity 1031 → 364, best checkpoint at step 75; the train/held-out curve is shown live | Demonstrated |
| LoRA (frozen base, low-rank A·B, scaling, merge) | `LoRALinear`, `apply_lora`, `run_lora_demo` | Adapts the trained Transformer to a new task live in the app | Demonstrated |
| QLoRA | — | Would combine INT8/INT4 base weights with LoRA | Theoretical |

### L6 — Optimizing LLMs
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Expert networks with their own input groups | `Expert`, `EXPERT_FEATURES` | Technical knowledge, Communication, Problem solving, Answer relevance | Implemented |
| Router / gating, top-k routing (k = 2), weighted combination | `TopKRouter`, `MoELayer` | Expert panel on every answer and in every report | Implemented |
| Load-balancing auxiliary loss, expert utilisation | `load_balancing_loss`, `expert_utilization` | Used in training (final 1.00 in `artifacts/meta.json`, ideal 1.00); reported over saved answers | Implemented |
| KV cache | `MultiHeadAttention(past_kv, use_cache)` | Identical output, measured speed-up | Demonstrated |
| Grouped-query / multi-query attention | `MultiHeadAttention(n_kv_heads=...)` | Cache memory comparison | Demonstrated |
| INT8 quantisation | `Int8Linear`, `quantize_int8` | Quantises the real Transformer; size and agreement reported | Demonstrated |
| Magnitude pruning, sparsity | `magnitude_prune`, `sparsity` | Agreement with the unpruned Transformer from 0 % to 95 % of weights removed | Demonstrated |
| Knowledge distillation | `train_moe` | The MoE student learns to reproduce the rubric (teacher) | Implemented |

The MoE is trained to reproduce the rubric from synthetic answers (test error ≈ 3.6 points, `artifacts/meta.json`). **The rubric remains the official score**; the MoE gives a second opinion with visible routing.

### L7 — Self study
| Concept | Implementation | Role | Status |
|---|---|---|---|
| Self-consistency (sample N, majority vote) | `self_consistent`, `choose_next(votes=...)` | Next question = the choice most samples agree on (default 5 votes) | Implemented |
| Chain-of-thought reasoning | — | The app shows formulas and evidence instead of hidden reasoning | Theoretical |
| RLHF, DPO, GRPO, distributed training, FlashAttention | — | Not implemented and not claimed | Theoretical |


## Selected Topics labs added after the lecture mapping

| Lab | Delivered | Where | Evidence |
|---|---|---|---|
| Lab 5 – Pretraining and training optimisations | Shifted-target next-token training, **gradient accumulation** (equal to one big batch under `torch.allclose`), **gradient checkpointing** (identical gradient, activation bytes kept for backward drop to about a third, roughly +20 to 30 % time on this CPU, timing varies from run to run), **bf16 autocast** (CPU), early-stopping view of held-out perplexity | `nn/training_opts.py`, `tests/test_nn.py` | `docs/LAB5_RESULTS.md` (regenerate with `python -m masaar.nn.training_opts`) |
| Lab 8 – evaluation rigor | Grader-vs-human protocol with baselines (answer length, keyword overlap, predict-the-mean), bootstrap intervals, inter-rater agreement. **No human labels exist yet**; the harness produces the result once the team labels answers | `grader_eval.py` | `docs/DISCUSSION_GUIDE.md` section 3 |

Not covered by the product, on purpose (see `docs/DISCUSSION_GUIDE.md` section 4): RAG and reranking, ReAct/agents, chain-of-thought prompting experiments, SFT/QLoRA on a real model, NF4 (INT8 is used instead).

## Recommender Systems course

| Course material | Delivered | Where |
|---|---|---|
| Sec 2 popularity | `PopularityRecommender` (demand prior without interactions, log saves with them) | `recsys/models.py` |
| Sec 3 memory-based CF | `ItemCF`, `UserCF` | `recsys/models.py` |
| Sec 4 knowledge-based and case-based | constraints (level, place, role) + weighted normalised distance, explanations | `recsys/models.py`, `recsys/base.py` |
| Sec 5 association rules | Apriori from scratch (tested against mlxtend), rules, next-skill suggestions | `recsys/models.py` |
| Sec 7 content-based | TF-IDF with cosine, Euclidean, Manhattan | `recsys/models.py` |
| Ch 5 matrix factorisation | truncated SVD with fold-in for new users | `recsys/models.py` |
| Ch 6 hybrid | weighted blend, cold-start switch, MMR diversity, tuned weights | `recsys/models.py`, `recsys/evaluate.py` |
| Ch 7 clustering | k-means job families, silhouette | `recsys/models.py` |
| Not implemented | classification-based buy-propensity (Sec 5), neural CF (ch 9) | – |

The two courses meet in `recsys/loop.py` and `engine/adaptive.py` (`focus_topics`); see `docs/RECSYS.md`.
