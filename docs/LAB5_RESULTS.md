# Lab 5 - training optimisations on MASAAR's tiny LM (auto-generated)

Model 210,391 parameters, 4,805 training tokens, context 64, effective batch 32, 240 steps, CPU. Same seed and data order in every run. Perplexity is on held-out questions.

## 1. Gradient accumulation gives the same gradient

| micro-batches | max abs difference vs one big batch | allclose |
|---|---|---|
| 2 x 16 | 1.02e-08 | True |
| 4 x 8 | 1.12e-08 | True |
| 8 x 4 | 9.31e-09 | True |

## 2. Gradient checkpointing: same gradient, fewer saved activations, more compute

Gradient identical to the plain pass: max abs difference 0.00e+00 (allclose: True).  
Bytes kept for backward (activations, parameters excluded): plain 29,147,140, checkpointed 10,199,044 (35% of plain; this is a proxy for activation memory, not GPU peak memory).  
Time per forward+backward step: 0.025 s plain, 0.0322 s checkpointed (+29%).

## 3. Training runs

| Run | sequences processed | seconds | best held-out perplexity (step) | final perplexity | largest parameter difference vs baseline |
|---|---|---|---|---|---|
| baseline (batch 32) | 7,680 | 6.23 | 364.657 (80) | 2015.56 | 0.00e+00 |
| accumulation 4 x 8 | 7,680 | 8.25 | 364.657 (80) | 2015.56 | 3.11e-03 |
| small batch 8 (no accumulation) | 1,920 | 2.39 | 384.943 (120) | 736.187 | 4.40e-01 |
| checkpointing | 7,680 | 7.53 | 364.657 (80) | 2015.56 | 0.00e+00 |
| bf16 autocast | 7,680 | 5.19 | 364.631 (80) | 2008.077 | 1.63e-01 |

How to read it. Accumulation and checkpointing re-organise the same computation, so their gradients match to float rounding (tables 1 and 2). Adam divides by a running gradient scale, which turns a 1e-8 rounding difference into about 2e-6 in the parameters after one step and much more after hundreds (measured on this model: 1.8e-06 after 1 step, 2.7e-05 after 10, 5.4e-04 after 120), so the parameter column is not exactly zero for accumulation; the held-out perplexity is what to compare. Final perplexity rises after the best step because a model this small memorises its ~5k training tokens (hence early stopping, as in `train_lm`). Checkpointing recomputes identical values, so it stays at 0. bf16 changes the arithmetic itself. A smaller real batch changes the optimisation: it processes 4x fewer sequences for the same number of steps, and with only ~5k training tokens the model is still early in training, so differences between runs of this size are not evidence about large-scale training.
