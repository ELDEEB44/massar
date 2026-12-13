# أسئلة مناقشة السليكتد وإجاباتها

الإجابات مختصرة عن قصد: اللي تتقال في 20 إلى 40 ثانية. بعد كل إجابة اسم الملف اللي تفتحه لو الدكتورة قالت "ورّيني الكود". الأرقام من `artifacts/meta.json` و `docs/LAB5_RESULTS.md`.

**القاعدة:** لو مش عارف، قول "مش متأكد، بس الكود بيعمل كذا" وافتح الكود. ماتألفش رقم.

---

## أسئلة عامة (كل التيم لازم يعرفها)

**إيه المشروع وإيه علاقته بالمادة؟**
MASAAR بيعمل interview تقني: بيسأل سؤال، بيقيّم الإجابة، وبيقرر السؤال الجاي (أصعب أو أسهل أو متابعة). الموديلات اللي اتشرحت في المحاضرات (tokenizer, Word2Vec, RNN/LSTM/GRU, Transformer, MoE, decoding, LoRA, KV cache) كتبناها من الصفر وكل واحد منها شغّال جوه المنتج وفي صفحة **How it works**.

**إيه اللي بيحدد الدرجة الرسمية؟**
الـ **rubric**: 6 معايير، كل معيار معادلة ثابتة بأوزان ظاهرة على إشارات من الإجابة. الدرجة = `0.25 × technical + 0.15 × (relevance + depth + problem_solving + communication + completeness)`. مفيش موديل بيغيّر الدرجة، فكل رقم ليه تفسير تقدر تفتحه.
(`part1_rubric_grader.py`: `RUBRIC`, `overall_score`)

**الموديلات اتدرّبت على داتا حقيقية؟**
لا. اتدرّبت على بنك الأسئلة بتاعنا (59 سؤال في 16 topic) ونصوص متولّدة منه. ده معناه إن الأرقام بتقيس "الموديل اتعلّم المادة اللي اتدرّب عليها"، مش تعميم على كلام الناس. قولها بنفسك قبل ما تتسأل.

**إيه اللي ماعملتوش من الكورس وليه؟**
RAG والـ reranker (محتاجين corpus مستندات والمنتج مالوش)، ReAct/agents (مفيش tool محتاجه المنتج)، SFT/QLoRA على موديل حقيقي (مفيش GPU ولا dataset)، RLHF/DPO/FlashAttention. مش بنقول إنهم معمولين. الـ LoRA متعمل على الـ classifier الصغير واستخدمنا INT8 بدل NF4.

**مين كتب الكود؟ استخدمتوا AI؟**
قولها بوضوح من الأول: استخدمنا AI مساعد في الكتابة (Lab 1 بيطلب الإقرار ده). وكل واحد فينا بيشرح الجزء بتاعه سطر بسطر وبيعرف يقول ليه كل قرار. وده بنثبته بالتستات اللي بتشتغل قدامها.

**إزاي عارفين إن الكود صح؟**
فيه تستات لكل جزء (مكتوبة في `README.md`)، وأهمها: `test_attention_matches_pytorch` (الـ attention بتاعنا = PyTorch)، `test_kv_cache_matches_full_recompute` (الـ cache بيدّي نفس الناتج)، `test_training_optimisations_are_exact_and_checkpointing_saves_activations`.

---

## جزء 1: الـ pipeline والـ prompting والـ rubric والتقييم

**إزاي الـ interview بيمشي؟**
`start` بيجهّز الـ state ويختار أول سؤال حسب الـ level. `submit` بيسجّل الإجابة، بيعمل `evaluate`، بعدين `decide` بيقرر (clarify / followup / harder / same / easier / finish)، وبعدين `choose_next` بيختار السؤال الجاي. الـ state كله dict عادي فيتحفظ في الـ session.
(`part1_pipeline_interview_loop.py`)

**إزاي الـ rubric بيتحسب؟ ممكن مثال؟**
كل معيار = `validity × (أوزان على إشارات)`. مثلاً `completeness = validity × (0.70·coverage + 0.30·length)`، و`technical = validity × (0.60·coverage + 0.25·similarity + 0.15·topic confidence)`. الـ coverage هي نسبة الـ concepts اللي الإجابة غطّتها، والـ similarity جاية من الـ embeddings، والـ topic confidence من الـ Transformer.
(`part1_rubric_grader.py`: `RUBRIC`, `rubric_from_features`)

**يعني إيه validity وليه بتضرب في كل معيار؟**
هي مقياس "ده كلام ولا لأ": نسبة الـ stop-words، ونسبة الكلمات المختلفة (التكرار بيقلّلها)، وعدد الـ BPE tokens للكلمة (الكلام العبثي بيتقسّم لقطع صغيرة كتير). بتضربها في كل معيار عشان إجابة عبثية أو keyword stuffing ماتاخدش درجة حتى لو فيها كلمات صح. وفي **echo check**: لو الإجابة معظمها كلمات السؤال نفسه (≥ 80% من كلماتها المهمة وقصيرة) الـ validity بتتضرب في 0.25.
(`extract_signals`)

**الإجابة "مش عارف" بتتحسب إزاي؟**
جمل زي "I don't know / not sure" مابتتحسبش في الـ concept matching (regex `NEGATION`)، فالإجابة اللي بتذكر الكلمة وتقول إنها مش متأكدة ماتاخدش credit. (تست: `test_negated_sentences_do_not_count`)

**ليه rubric ثابت مش LLM؟**
عشان الدرجة تتفسّر وتتكرر وتتختبر (`test_rubric_is_a_pure_function_of_signals`)، ومتشتغلش لو مفيش إنترنت أو API key. الـ LLM اختياري: لو `ANTHROPIC_API_KEY` موجود بيولّد الأسئلة، وأي فشل (مفتاح ناقص، timeout، JSON غلط) بيرجّع للـ bank من غير ما الـ interview يقف.
(`part1_llm_provider_with_fallback.py`)

**إيه الفرق بين zero-shot و few-shot عندكم؟**
الاتنين: role + task + JSON schema صارم. الـ few-shot بيزوّد مثالين من البنك لنفس الـ role عشان يثبّت الأسلوب والصعوبة. الـ reply بيتحقق منه `parse_json` قصاد الـ schema، والـ history بيتضاف من الأحدث للأقدم لحد ميزانية 1200 token.
(`part1_prompts_zero_few_shot.py`)

**الـ grader دقيقته كام؟**
**لسه ماتقاسش** وده أهم نقطة ضعف: الإجابات اللي اتجرّب عليها اتكتبت من الـ reference نفسه فإثباتها ضعيف. الأداة جاهزة (`grader_eval.py`): تلات ناس بيقيّموا كل إجابة من غير ما يشوفوا درجة السيستم، وبنقيس Spearman وquadratic kappa مقابل 3 baselines (طول الإجابة، تداخل الكلمات، متوسط ثابت) مع bootstrap CI، وبنقيس اتفاق البشر مع بعض كحد أقصى. الرقم هيتقال بعد ما نجمع الـ labels.
(`part1_lab8_grader_vs_humans.py`)

**نقط الضعف؟**
مفيش قياس دقة قصاد بشر لحد دلوقتي، والـ rubric أوزانه اخترناها ومش متضبطة على داتا.

---

## جزء 2: الـ embeddings والـ sequential models

**إزاي الـ BPE tokenizer شغّال؟**
بنقسم كل كلمة لحروف + علامة نهاية `</w>`، بنعدّ الأزواج المتجاورة (موزونة بتكرار الكلمة)، وبندمج أكتر زوج تكراراً، ونكرر 800 مرة. قايمة الـ merges بالترتيب هي الـ tokenizer. الـ vocab = 855. وفي الـ encode بنطبّق الـ merges بنفس الترتيب، والحرف المجهول بيرجع `<unk>`.
(`part2_bpe_tokenizer.py`، تست: `test_bpe_learns_merges_and_roundtrips`)

**BPE بيتستخدم فين في المشروع؟**
بيغذّي الـ Transformer classifier، والـ TF-IDF embeddings، وحساب ميزانية الـ prompt، وإشارة الـ validity (tokens per word).

**الـ Word2Vec شغّال إزاي؟**
Skip-gram: لكل كلمة مركز وكلمة في الـ window بنعظّم `log σ(u_c·v_t) + Σ log σ(−u_k·v_t)` والـ negative words بتتسحب من توزيع الكلمات مرفوع لـ 3/4. اتدرّب على بنك الأسئلة: vocab 747، بُعد 48، 13,094 زوج، 40 epoch، loss نهائية 1.216. مثال: "join" جنب "left" و"inner" و"null".
(`part2_word2vec_skipgram.py`، تست: `test_word2vec_learns_cooccurrence`)

**الـ sentence embeddings جاية منين؟**
نسختين خلف نفس الـ interface: لو `sentence-transformers` موجودة بنستخدم MiniLM الجاهز، ولو لأ (وده الافتراضي في الـ demo) بنستخدم TF-IDF على الـ BPE tokens (unigrams + bigrams) متعيّر L2. الـ UI بيكتب أي واحد اشتغل. و`calibrate` بيحوّل الـ cosine لمقياس 0..1.
(`part2_sentence_embeddings.py`)

**إزاي قارنتوا RNN و LSTM و GRU و Transformer؟**
اتدرّبوا من الصفر على نفس المهمة ونفس الداتا (2,184 تدريب، 386 اختبار). النتيجة: RNN 85.2% (64,016 parameter) ← GRU 93.3% (80,528) ← LSTM 93.8% (88,784) ← Transformer 97.9% (122,832). الـ RNN البسيط من غير gates فالـ gradient بيضعف على الجمل الطويلة، والـ gates بتحل ده، والـ attention بتشوف الجملة كلها مرة واحدة.
(`part2_rnn_lstm_gru.py`، تست: `test_gru_from_scratch_ignores_padding_and_gates_are_valid`)

**الـ GRU بيعمل إيه بالظبط؟**
`z` (update gate) بيقرر قد إيه نحدّث الحالة، `r` (reset gate) بيقرر قد إيه نفتكر من الحالة القديمة في الـ candidate، وبعدين `h_t = (1−z)·h_{t−1} + z·ĥ_t`. الـ padding بيسيب الحالة زي ما هي.

**ليه الفرق بين Transformer و GRU مش دليل إن Transformer أحسن عموماً؟**
المهمة صغيرة (topic classification على 59 سؤال متضخّمين) والفروق ما اتكرّرتش بـ seeds كتير. بنقول إنها مقارنة على المهمة دي بس.

---

## جزء 3: الـ Transformer والـ LoRA

**اشرح الـ Transformer اللي كتبتوه.**
Embedding (مضروب في √d) + positional encoding جيبي (sin/cos) ← N blocks. كل block: LayerNorm ثم multi-head attention ثم residual، وبعدين LayerNorm ثم FFN (Linear ← GELU ← Linear) ثم residual. وبعد الـ blocks LayerNorm نهائي وmasked mean pool وطبقة topic. الإعدادات: d_model 64، 4 heads، 2 layers، d_ff 128 = 122,832 parameter.
(`part3_transformer_from_scratch.py`)

**معادلة الـ attention؟ وليه بنقسم على √d_k؟**
`softmax(QKᵀ/√d_k + mask)·V`. من غير القسمة الـ dot products بتكبر مع d_k فالـ softmax بيتشبّع وgradient بيصغر. والـ mask بيخلّي الـ padding (وفي الـ LM المستقبل) مايتشافش.
(تستات: `test_attention_matches_pytorch`, `test_causal_mask_blocks_future`)

**ليه multi-head؟**
كل head بتتعلم علاقة مختلفة في فضاء أصغر، وبنجمع الناتج. بنفس التكلفة تقريباً.

**إزاي بتدرّبوا الـ classifier وإيه معنى 97.9%؟**
بنولّد نصوص من بنك الأسئلة (نص السؤال، الـ reference، أنماط الـ concepts) بـ augmentation بسيط (قص، حذف كلمات، قلب 3 كلمات)، 40 عينة لكل سؤال، وبنقسم عشوائي. **التنبيه:** الـ test ده من نفس الـ 59 سؤال، فـ 97.9% بتقيس "يعرف topic اللي اتدرّب عليه"، مش تعميم على إجابات جديدة. وده مذكور هنا قبل ما حد يسأل.
(`part3_train_topic_classifier.py`)

**اشرح الـ LoRA.**
بنجمّد الموديل ونضيف لكل Linear مستهدف `ΔW = (α/r)·B·A` حيث `A: r×d_in` و`B: d_out×r` و`r` صغير. الـ `B` بيبدأ بأصفار فالموديل المعدّل بيبدأ **مطابق** للأصلي، وبعد التدريب ممكن ندمج `ΔW` في `W` من غير تكلفة في الـ inference.
(`part3_lora.py`، تست: `test_lora_starts_identical_and_trains_few_params`)

**إيه اللي عملتوه بالـ LoRA فعلاً؟**
أخدنا الـ topic Transformer المدرّب وجمّدناه وحطّينا adapters (rank 4) على الـ query والـ value في كل attention layer وطبقة جديدة للمهمة الجديدة: "السؤال ده بتاع أنهي role؟". بنتدرّب على 2,568 parameter من 124,360 (2.06%). الدقة من 23.3% قبل (الـ chance = 12.5%) لـ 95.7% بعد 25 epoch على 116 عينة اختبار.
(`part3_lora_demo.py`)

**ليه ده مش fine-tuning حقيقي لـ LLM؟**
صح، ده موديل صغير على مهمة صغيرة. بيثبت الفكرة والرياضيات (التهيئة بصفر، عدد الـ parameters، الدمج) مش الأداء على موديل كبير. بنقولها كده.

---

## جزء 4: الـ generation والـ adaptive والـ pre-training

**اشرح الـ decoding strategies اللي عملتوها.**
Greedy: argmax. Temperature: `softmax(logits/T)` (T صغير يقرّب من greedy وT كبير يسطّح). Top-k: نسيب أحسن k بس. Top-p: أصغر مجموعة مجموع احتمالاتها ≥ p. Beam search: بنحتفظ بأحسن `beams` تسلسل جزئي بمجموع log-probs مقسوم على طول التسلسل^penalty.
(`part4_decoding_greedy_topk_topp_beam.py`، تستات: `test_decoding_filters`, `test_beam_search_finds_higher_probability_than_greedy`)

**ليه بتستخدموا decoding لاختيار سؤال مش token؟**
الفكرة نفسها: عندنا scores للاختيارات (الأسئلة المتاحة) ومش عايزين نختار نفس الأعلى كل مرة. بنحسب لكل سؤال `logit = 2.0·[الصعوبة مطابقة] + 0.6·[topic ماتغطاش] + 1.0·[نفس الـ topic وإحنا بننزل] + 0.5·[topic جديد وإحنا بنطلع] + 1.5·[topic مطلوب من الوظيفة ولسه ماتغطاش]`، وبنطبّق temperature 0.7 وtop-k 3 وtop-p 0.9 ونسحب.
(`part4_adaptive_interview_self_consistency.py`: `candidate_logits`, `choose_next`)

**إيه قواعد القرار (decide)؟**
إجابة أقل من 8 كلمات أو validity < 0.4 ← اسأل تاني (clarify، ومش بنعملها على سؤال المتابعة). درجة ≥ 75 ← أصعب. بين 50 و75 ← متابعة على أول concept ناقص لو في، وإلا نفس الصعوبة. أقل من 50 ← أسهل وسؤال تشخيصي على نفس الـ topic. القواعد شفافة وبتشتغل من غير LLM. (تست: `test_adaptive_rules`)

**إيه الـ self-consistency؟**
بدل ما نثق في عيّنة واحدة بنسحب 5 عينات (votes = 5) ونختار اللي اتفقوا عليه أكتر (majority vote)، والتعادل بيروح لأول اختيار ظهر. مع votes = 1 بتبقى sampling عادي. (تست: `test_self_consistency_majority_vote`)

**الـ LM الصغير: اتدرّب على إيه وإيه النتيجة؟**
Decoder-only بـ 210,391 parameter على next-token prediction بـ cross-entropy، على 4,805 token تدريب و790 تحقق. الـ perplexity على التحقق نزلت من 1030.6 لـ **363.7 عند الخطوة 75**، وبعدها الـ train perplexity استمرت تنزل (لحد 1.6) والـ val طلعت (لـ 2,950 عند الخطوة 275) يعني **حفظ**. فبنستخدم early stopping وبنرجع لـ checkpoint الخطوة 75.
(`part4_pretrain_tiny_lm.py`، تست: `test_tiny_lm_perplexity_improves`)

**ليه الـ LM بيحفظ؟**
210 ألف parameter قصاد 4,805 token بس. الموديل أكبر من الداتا، فبيحفظها. الدرس: perplexity التدريب لوحدها مضللة، لازم validation.

**ده LM بيولّد أسئلة المنتج؟**
لا. الـ LM بيستخدم في المقارنة بين greedy و beam و nucleus على توزيعات اتعلّمناها فعلاً، وفي الـ demo. الأسئلة بتيجي من البنك أو من الـ LLM الاختياري.

---

## جزء 5: التحسين (L6) و Lab 5

**اشرح الـ Mixture of Experts عندكم.**
4 experts (كل واحد MLP صغير بيشوف مجموعة إشارات خاصة بيه)، وrouter خطي ← softmax ← top-2 ← renormalise. المخرج `y = Σ g_i·E_i(x)` على الـ top-2 بس. بنقيّم 6 معايير.
(`part5_mixture_of_experts.py`، تست: `test_moe_top_k_routing_and_aux_loss`)

**إيه الـ load-balancing loss وليه محتاجينها؟**
من غيرها الـ router بيبعت كل حاجة لـ expert أو اتنين والباقي يموت. `L_aux = N·Σ f_i·P_i` حيث `f_i` نسبة الـ slots اللي راحت لـ expert `i` و`P_i` متوسط احتمال الـ router. التوازن الكامل = 1. عندنا 1.003، والتوزيع 26.9 / 23.5 / 25.0 / 24.6%.

**الـ MoE بيغيّر الدرجة؟ اتدرّب على إيه؟**
لا. الدرجة الرسمية هي الـ rubric. الـ MoE اتدرّب بـ **distillation** من الـ rubric على 4,947 إجابة synthetic (كويسة، ناقصة، off-topic، عبثية، keyword-stuffed، منسوخة، متردّدة)، بخطأ متوسط ≈ 3.6 نقطة على الـ test. بيدّي "رأي تاني" والـ UI بيعرض الـ routing والاتفاق. ده تقليد للـ rubric مش تحسين عليه، وبنقولها.
(`part5_train_moe_distillation.py`)

**إيه الـ KV cache؟**
في التوليد كل خطوة بتحتاج keys و values للـ tokens اللي فاتت. بدل ما نحسبهم من أول تاني كل مرة، بنخزّنهم ونمرّر الـ token الجديد بس. الناتج **نفسه** بالظبط (تست: `test_kv_cache_matches_full_recompute`) والسرعة أحسن. الحجم = `2 · layers · batch · seq · kv_heads · head_dim · bytes`.
(`part5_kv_cache_gqa_int8_pruning.py`)

**الفرق بين MHA و GQA و MQA؟**
عدد الـ heads بتاعة الـ keys/values. MHA: كل query head ليه KV خاص. GQA: مجموعات من الـ query heads بتشارك KV (`n_kv_heads < heads`). MQA: KV واحد للكل. كل ما قلّ عدد الـ KV heads الـ cache أصغر (في الـ demo 32 ← 8 ← 1) مع خسارة جودة محتملة. (تست: `test_gqa_and_mqa_shapes`)

**إيه الـ INT8 quantization والـ pruning اللي عملتوه؟**
INT8: لكل Linear بنخزّن الـ weights كـ int8 + scale لكل output channel (symmetric) ونعمل dequantize وقت الحساب. Pruning: بنصفّر أصغر نسبة من الـ weights بالقيمة المطلقة (unstructured magnitude). بنقيس الحجم والخطأ. ماعملناش NF4 ولا structured pruning.
(تستات: `test_kv_memory_and_quantisation`, `test_magnitude_pruning`)

**اشرح Lab 5 ونتايجه.**
تلات تقنيات، كل واحدة بنختبر **صحتها الأول** وبعدين تكلفتها (240 خطوة، batch فعّال 32، CPU):
- **Gradient accumulation**: نفس الـ gradient (فرق ≈ 1e-8 بـ allclose). مكسبه إنك تحاكي batch كبير بذاكرة صغيرة، وبيكلّف وقت أكتر (8.25 ثانية قصاد 6.23).
- **Checkpointing**: نفس الـ gradient بالظبط، والـ activations المحفوظة 10.2MB قصاد 29.1MB (35%) بتكلفة +29% وقت. ده مقياس بديل لذاكرة الـ activations، مش ذاكرة GPU فعلية.
- **bf16**: أسرع شوية (5.19 ثانية قصاد 6.23) والـ perplexity مطابقة تقريباً (364.63 قصاد 364.66).
(`part5_lab5_training_optimisations.py`، تست: `test_training_optimisations_are_exact_and_checkpointing_saves_activations`)

**ليه الـ parameters مش صفر في الـ accumulation؟**
الـ gradient متطابق، لكن Adam بيقسم على مقياس gradient متحرك فالفرق الصغير جداً (1e-8) بيكبر مع الخطوات. الأصح نقارن الـ held-out perplexity، واللي طلعت **متطابقة** (364.657). موضّح في `docs/LAB5_RESULTS.md`.

**ليه الأرقام مش دليل على التدريب الكبير؟**
الموديل صغير والداتا ~5 آلاف token، فالفروق بين الـ runs في الحجم ده مش دليل على سلوك التدريب على نطاق كبير. القياس هنا يثبت إن التقنية **صح** وكام بتكلّف على الجهاز ده.

---

## أسئلة "على الكل" (أي حد يجاوب)

**لو معاكم أسبوع زيادة تعملوا إيه؟**
أولاً نقيس دقة الـ grader قصاد تقييم بشري (الأداة جاهزة). تاني نضيف retrieval فوق مصادر المذاكرة ونقيس hit@k. تالت نقيّم الـ classifier على إجابات مكتوبة بإيدينا مش متولّدة من البنك.

**إيه أضعف نقطة في المشروع؟**
إن الـ grader مش مقيس قصاد بشر، وإن الـ classifier متقيّم على نفس البنك اللي اتدرّب عليه. الاتنين بنعترف بيهم في الـ README وعندنا خطة لكل واحدة.

**إيه أقوى نقطة؟**
كل تقنية اتكتبت من الصفر وليها تست بيثبت إنها صح (مش بس "بتشتغل")، والدرجة النهائية شفافة وتتفسّر، والنتايج والقيود مكتوبة بصراحة.
