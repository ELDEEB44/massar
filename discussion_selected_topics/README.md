# مناقشة مادة Selected Topics in AI (AIE417): اقرأ ده الأول

الفولدر ده فيه **الأجزاء بتاعة السليكتد بس** من المشروع الكبير (MASAAR، المحاور الذكي)، متقسمة على 5 أجزاء (جزء لكل واحد في التيم).

| الملف | فيه إيه |
|---|---|
| `README.md` | الخريطة دي: كل جزء، ملفاته، جملة الـ 30 ثانية، الأرقام اللي تتحفظ، الأوامر |
| `TEAM_SPLIT.md` | مين ياخد أنهي جزء، وإزاي تذاكروا وتتدربوا النهاردة |
| `QUESTIONS.md` | الأسئلة المتوقعة من الدكتورة وإجاباتها، جزء جزء، ونقط الضعف بصراحة |
| `code/` | نسخ من الكود المهم، اسم كل ملف بيبدأ برقم الجزء (`part1_...` لحد `part5_...`) و `common_...` للصفحة المشتركة |

> الملفات اللي في `code/` **نسخ للقراءة فقط**. الأصل اللي بيشتغل في `masaar/nn/` و `masaar/engine/`. لو غيّرت حاجة في الأصل شغّل `python scripts/build_discussion_folders.py` والتست `tests/test_discussion_folders.py` بيقولك لو في نسخة اتأخرت عن الأصل.

## الفكرة في جملة

MASAAR بيعمل interview تقني ذكي: بيسأل سؤال، بيقيّم إجابتك بـ **rubric** بيعتمد على إشارات من نماذج عملناها **من الصفر** (Transformer, GRU/LSTM/RNN, Word2Vec, MoE...)، وبيقرر السؤال الجاي (أصعب/أسهل/متابعة) بنفس رياضيات اختيار الـ token الجاي. كل محاضرة من L1 لـ L7 ليها مرحلة شغّالة في صفحة **How it works** وفي المنتج نفسه.

```
سؤال ──► إجابة المستخدم ──► BPE tokenizer ──► Transformer (topic) + embeddings (similarity) + قواعد (concepts)
                                                         │
                                          rubric: 6 معايير ──► الدرجة الرسمية      MoE: رأي تاني (مش بيغيّر الدرجة)
                                                         │
                       decide(): أصعب / أسهل / متابعة ──► choose_next(): temperature + top-k + top-p + self-consistency
```

## الأجزاء الخمسة

| # | الجزء | المحاضرات | الملفات في `code/` | جملة الـ 30 ثانية |
|---|---|---|---|---|
| 1 | الـ pipeline والـ prompting والـ rubric والتقييم | L1، Lab 8 | `part1_pipeline_interview_loop`, `part1_pipeline_toolkit`, `part1_prompts_zero_few_shot`, `part1_llm_provider_with_fallback`, `part1_rubric_grader`, `part1_lab8_grader_vs_humans` | الـ interview بيمشي: سؤال ← تقييم ← قرار ← سؤال. الـ prompt عندنا zero-shot و few-shot بـ JSON schema متحقق منه وميزانية context. الـ LLM اختياري وأي فشل بيرجّع للـ bank. الدرجة الرسمية rubric شفاف (6 معايير بمعادلات ثابتة)، ومقياس دقته قصاد ناس عندنا جاهز بس **لسه ماتقاسش** لأن الـ labels البشرية مش موجودة. |
| 2 | الـ embeddings والـ sequential models | L2 | `part2_bpe_tokenizer`, `part2_word2vec_skipgram`, `part2_sentence_embeddings`, `part2_rnn_lstm_gru` | BPE من الصفر (800 merge) بيغذّي كل الموديلات وبيكشف الكلام المش مفهوم. Word2Vec skip-gram بـ negative sampling. Sentence embeddings بـ TF-IDF على BPE. RNN/LSTM/GRU من الصفر على نفس المهمة: RNN 85.2% ← GRU 93.3% ← LSTM 93.8% ← Transformer 97.9%. |
| 3 | الـ Transformer والـ LoRA | L3، L5 | `part3_transformer_from_scratch`, `part3_train_topic_classifier`, `part3_lora`, `part3_lora_demo` | Encoder كامل من الصفر: positional encoding وQKV وscaled dot-product وmulti-head وFFN وresidual وLayerNorm (122,832 parameter)، بيتدرّب على تحديد topic الإجابة. LoRA: نجمّد الموديل ونتعلّم `ΔW = (α/r)·B·A` بـ ~2% parameters بس عشان مهمة جديدة. |
| 4 (الليدر) | الـ generation والـ adaptive والـ pre-training | L4، L5، L7 | `part4_decoding_greedy_topk_topp_beam`, `part4_adaptive_interview_self_consistency`, `part4_pretrain_tiny_lm` | greedy وtemperature وtop-k وtop-p وbeam search من الصفر. بنستخدمهم عشان **نختار السؤال الجاي** من أسئلة متسجّلة، وself-consistency بيصوّت على 5 عينات. وفيه LM صغير (210k parameter) اتدرّب على next-token، perplexity نزلت من 1031 لـ 364 وبعدها بدأ يحفظ فوقفنا بـ early stopping. |
| 5 | التحسين (L6) و Lab 5 | L6، Lab 5 | `part5_mixture_of_experts`, `part5_kv_cache_gqa_int8_pruning`, `part5_train_moe_distillation`, `part5_lab5_training_optimisations` | MoE بـ 4 experts وrouter top-2 وload-balancing loss، بيتدرّب بـ distillation من الـ rubric (رأي تاني مش بديل). KV cache (نفس الناتج بسرعة أكبر)، GQA/MQA، INT8، pruning. Lab 5: gradient accumulation (نفس الـ gradient)، checkpointing (35% من الـ activations بس، +29% وقت)، bf16. |
| مشترك | صفحة How it works | الكل | `common_how_it_works_page` | 11 مرحلة، كل واحدة شغّالة لايف وعليها اسم المحاضرة. الصفحة دي هي الـ demo للتيم كله. |

### صفحة How it works: كل مرحلة وبتاعة مين

| المرحلة | المحاضرة | الموضوع | الجزء |
|---|---|---|---|
| 1 | L1 · L2 | BPE tokenisation | 2 |
| 2 | L2 | Word2Vec | 2 |
| 3 | L2 · L3 | RNN ← LSTM ← GRU ← Transformer | 2 و 3 |
| 4 | L2 | Sentence embeddings والـ retrieval | 2 |
| 5 | L1 | الـ grounded rubric | 1 |
| 6 | L6 | Mixture of Experts | 5 |
| 7 | L4 · L7 | الـ decoding والـ self-consistency | 4 |
| 8 | L4 · L5 | Pre-training الـ tiny LM | 4 |
| 9 | L1 | Prompt engineering وسياق الـ context | 1 |
| 10 | L6 | KV cache وGQA وquantisation وpruning | 5 |
| 11 | L5 | LoRA | 3 |

## أرقام لازم تتحفظ (من `artifacts/meta.json` و `docs/LAB5_RESULTS.md`)

- **Tokenizer:** 800 merge، vocab = 855.
- **Topic classifier:** (Transformer: d_model 64، 4 heads، 2 layers، d_ff 128) = 122,832 parameter، test accuracy 97.9%. GRU 80,528 par = 93.3%، LSTM 88,784 par = 93.8%، RNN 64,016 par = 85.2%.
  **تنبيه مهم:** الـ test ده split عشوائي من نصوص متولّدة من نفس الـ 59 سؤال، فهو بيقيس "بيعرف topic المادة اللي اتدرّب عليها"، مش تعميم على إجابات جديدة. شوف `QUESTIONS.md` (سؤال "هل الـ 97.9% معناه إنه بيعمّم؟").
- **Word2Vec:** vocab 747، dim 48، 13,094 زوج، 40 epoch، final loss 1.216.
- **Tiny LM:** 210,391 parameter، 4,805 token تدريب و 790 تحقق. val perplexity 1031 ← **364 عند الخطوة 75** (الأحسن)، وبعدها الـ train perplexity بتنزل والـ val بتطلع (حفظ) فبنرجع لـ checkpoint الخطوة 75.
- **MoE:** 4 experts، top-2، 4,947 عينة، متوسط الخطأ على الـ test ≈ 3.6 نقطة، load-balancing loss النهائية 1.003 (المثالي 1.00)، توزيع الـ experts 26.9 / 23.5 / 25.0 / 24.6%.
- **Rubric:** `الدرجة = 0.25 × technical + 0.15 × (relevance + depth + problem_solving + communication + completeness)`.
- **Decoding الافتراضي للأسئلة:** temperature 0.7، top-k 3، top-p 0.9، 5 votes.
- **Adaptive:** ≥ 75 ← أصعب، 50 لـ 75 ← متابعة (لو في concept ناقص) أو نفس المستوى، أقل من 50 ← أسهل، أقل من 8 كلمات أو validity < 0.4 ← اسأل تاني.
- **Lab 5** (240 خطوة، batch فعّال 32، CPU): accumulation = نفس الـ gradient (الفرق ~1e-8)، checkpointing = نفس الـ gradient و activations محفوظة 10.2MB قصاد 29.1MB (35%) بـ +29% وقت، bf16 = أسرع شوية (5.19 ثانية قصاد 6.23) والـ perplexity مطابقة تقريباً.

> الـ benchmark والـ timings بتتغير من تشغيل لتشغيل. المرجع الأخير: `artifacts/meta.json` و `docs/LAB5_RESULTS.md`.

## اللي ماعملناهوش (قوله بنفسك قبل ما يتسأل، ومبرراته في `docs/DISCUSSION_GUIDE.md` قسم 4)

- **RAG والـ reranker:** محتاجين corpus مستندات والمنتج مالوش. أقرب إضافة منطقية: retrieval فوق كتالوج مصادر المذاكرة وقياس hit@k.
- **ReAct/agents:** مفيش tool محتاجه المنتج.
- **Chain-of-thought experiments:** بنعرض معادلات وأدلة بدل "تفكير مخفي".
- **SFT / QLoRA على موديل حقيقي:** مفيش GPU ولا dataset. الـ LoRA متعمل على الـ classifier الصغير. بنستخدم INT8 بدل NF4.
- **RLHF و DPO و GRPO و FlashAttention وتدريب موزّع:** مش معمولين ومش بنقول إنهم معمولين.
- **دقة الـ grader قصاد بشر:** الأداة جاهزة (`grader_eval.py`) بس **لسه ماتعملش تقييم** (محتاجة labels من التيم).
- الـ LLM الحقيقي اختياري (محتاج `ANTHROPIC_API_KEY`)، ومفيش رقم في المشروع معتمد عليه.

## كل ملف في `code/` جاي منين

| الملف في `code/` | الأصل في المشروع | الأجزاء |
|---|---|---|
| `part1_pipeline_interview_loop.py` | `masaar/engine/interview.py` | الملف كله |
| `part1_pipeline_toolkit.py` | `masaar/engine/toolkit.py` | الملف كله |
| `part1_prompts_zero_few_shot.py` | `masaar/engine/prompts.py` | الملف كله |
| `part1_llm_provider_with_fallback.py` | `masaar/engine/providers.py` | الملف كله |
| `part1_rubric_grader.py` | `masaar/engine/evaluator.py` | `WEIGHTS`, `match_concepts`, `Signals`, `extract_signals`, `rubric_from_features`, `overall_score`, `evaluate` |
| `part1_lab8_grader_vs_humans.py` | `masaar/grader_eval.py` | الملف كله |
| `part2_bpe_tokenizer.py` | `masaar/nn/tokenizer.py` | الملف كله |
| `part2_word2vec_skipgram.py` | `masaar/nn/word2vec.py` | الملف كله |
| `part2_sentence_embeddings.py` | `masaar/engine/embeddings.py` | الملف كله |
| `part2_rnn_lstm_gru.py` | `masaar/nn/rnn.py` | الملف كله |
| `part3_transformer_from_scratch.py` | `masaar/nn/transformer.py` | الملف كله |
| `part3_train_topic_classifier.py` | `masaar/training.py` | `_augment`, `classifier_dataset`, `train_classifier` |
| `part3_lora.py` | `masaar/nn/lora.py` | الملف كله |
| `part3_lora_demo.py` | `masaar/nn/lora_demo.py` | الملف كله |
| `part4_decoding_greedy_topk_topp_beam.py` | `masaar/nn/decoding.py` | الملف كله |
| `part4_adaptive_interview_self_consistency.py` | `masaar/engine/adaptive.py` | الملف كله |
| `part4_pretrain_tiny_lm.py` | `masaar/nn/lm.py` | الملف كله |
| `part5_mixture_of_experts.py` | `masaar/nn/moe.py` | الملف كله |
| `part5_kv_cache_gqa_int8_pruning.py` | `masaar/nn/inference.py` | الملف كله |
| `part5_train_moe_distillation.py` | `masaar/training.py` | `synthetic_answers`, `moe_dataset`, `train_moe` |
| `part5_lab5_training_optimisations.py` | `masaar/nn/training_opts.py` | الملف كله |
| `common_how_it_works_page.py` | `app.py` | `stage`, `kv`, `seq_probs`, `page_hood` |

## ترتيب القراءة

1. `part2_bpe_tokenizer.py` ← 2. `part3_transformer_from_scratch.py` ← 3. `part1_rubric_grader.py` ← 4. `part1_pipeline_interview_loop.py` ← 5. `part4_adaptive_interview_self_consistency.py` ← 6. `part4_decoding_greedy_topk_topp_beam.py` ← 7. `part2_rnn_lstm_gru.py` ← 8. `part2_word2vec_skipgram.py` ← 9. `part5_mixture_of_experts.py` ← 10. `part5_kv_cache_gqa_int8_pruning.py` ← 11. `part3_lora.py` ← 12. `part4_pretrain_tiny_lm.py` ← 13. `part5_lab5_training_optimisations.py` ← 14. `part1_lab8_grader_vs_humans.py`.

## أوامر

```bash
streamlit run app.py                                   # افتح صفحة How it works (الأخيرة في الـ nav)
python -m pytest tests/test_nn.py tests/test_engine.py -q       # تست الموديلات والـ engine
python -m masaar.nn.training_opts                      # Lab 5: بيعيد القياس ويكتب docs/LAB5_RESULTS.md (دقايق قليلة)
python -m masaar.grader_eval questions --out questions.csv      # بداية تجربة الـ grader مقابل بشر
```

> **ماتشغّلش `python -m masaar.training` قبل المناقشة.** ده بيعيد تدريب كل الموديلات (حوالي 4 دقايق) وبيستبدل الـ artifacts، والأرقام اللي فوق (والـ screenshots) هتتغير. الـ artifacts اللي معاكم هي اللي عليها الأرقام دي.

## تستات بتثبت الكلام (في `tests/`)

| جزء | تستات |
|---|---|
| 1 | `test_scores_are_grounded_in_the_answer`, `test_evaluation_is_explainable`, `test_negated_sentences_do_not_count`, `test_rubric_is_a_pure_function_of_signals`, `test_prompt_context_budget`, `test_parse_json_validates_schema`, `test_llm_provider_uses_valid_reply_and_falls_back_on_errors`, `test_grader_eval_harness_measures_agreement`, `test_interview_flow_adapts_and_reports` |
| 2 | `test_bpe_learns_merges_and_roundtrips`, `test_bpe_serialisation`, `test_word2vec_learns_cooccurrence`, `test_gru_from_scratch_ignores_padding_and_gates_are_valid`, `test_lstm_and_rnn_cells_ignore_padding` |
| 3 | `test_attention_matches_pytorch`, `test_causal_mask_blocks_future`, `test_positional_encoding_values`, `test_topic_classifier_ignores_padding`, `test_lora_starts_identical_and_trains_few_params` |
| 4 | `test_decoding_filters`, `test_beam_search_finds_higher_probability_than_greedy`, `test_adaptive_rules`, `test_selection_prefers_target_difficulty_and_never_repeats`, `test_self_consistency_majority_vote`, `test_tiny_lm_perplexity_improves` |
| 5 | `test_moe_top_k_routing_and_aux_loss`, `test_moe_evaluator_experts_see_their_feature_groups`, `test_kv_cache_matches_full_recompute`, `test_gqa_and_mqa_shapes`, `test_kv_memory_and_quantisation`, `test_magnitude_pruning`, `test_training_optimisations_are_exact_and_checkpointing_saves_activations` |

لو الدكتورة سألت "إزاي عارفين إنه صح؟" افتح التست المناسب وورّيها.
