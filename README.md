# KSE UA Location Extraction 2026: transformer NER

Fine-tuned multilingual encoders (Hugging Face `Trainer` + Weights & Biases) that extract location mentions from Ukrainian and Russian Telegram posts.

**Best result: Public LB 0.6368.** This is a vote of XLM-R (low LR, high weight decay), mDeBERTa-v3 and XLM-R (cosine schedule). The best single model scores 0.6316 (XLM-R, low LR, high weight decay).

- Competition: https://www.kaggle.com/competitions/kse-ua-location-extraction-2026
- W&B project: https://wandb.ai/lyaroshenko-kse/kse-loc-2026
- Code: `notebook.ipynb` (EDA, validation, tuning, ensemble), `train.py` (one run per call), `ner_utils.py` (labels, decoding, inference, callbacks), `metric.py` (host metric)

## 1. Task and data

For every test text, the model must return the list of location strings that appear in it. The output is scored with set-based F1 against the gold strings (Section 3).

| File | Rows | Used as |
|---|---|---|
| `uk_geo_dataset.csv` (Ukr-Synth) | 1,010,000 (1,000,000 train + 10,000 `is_valid`) | 30k for train, 5k for `val_in` |
| `ru_geo_dataset.csv` (nerus) | ~8M (first 300k read) | 10k for train |
| `labeling_sample.csv` | 26 | `val_test` (the only labelled texts from the test domain) |
| `test.csv` | 477 | inference |

The training sources contain short, clean news sentences. The test set contains long Telegram posts with emoji, bullet lists, addresses and several sentences each. This domain gap is the main difficulty of the task (Section 4).

All runs use the same three fixed splits, saved to parquet once:
- **train**: 40k rows, made of 30k Ukrainian rows (`is_valid == 0`) and 10k Russian rows. The share of texts without locations is matched to `labeling_sample` (0.385).
- **val_in**: 5k Ukrainian rows taken from the host's `is_valid == 1` split (in-domain holdout).
- **val_test**: all 26 rows of `labeling_sample` (test-domain sanity check).

## 2. EDA

| Set | Rows | Ukrainian script | Russian script | Share with 0 locations | Locations per text |
|---|---|---|---|---|---|
| train | 40,000 | 0.743 | 0.200 | 0.385 | 0.93 |
| val_in | 5,000 | 0.984 | 0.000 | 0.767 | 0.33 |
| val_test | 26 | 0.923 | 0.038 | 0.385 | 1.23 |
| test | 477 | 0.895 | 0.069 | – | – |

Plots: `eda.png` (XLM-R token-length histogram for train vs test; script share by set).

Three findings changed decisions:
1. **Length.** Train texts are single sentences of about 25 tokens. Test posts are much longer: p95 = 314, p99 = 550, max = 926 XLM-R tokens. We therefore train with `max_len = 128` and run inference with `max_len = 512` and a sliding window (stride 128) whose overlapping chunk probabilities are averaged per token. Without the window, about 2% of test texts would be cut off.
2. **Language mix.** About 7% of test texts are written in Russian script. This justifies the 10k Russian rows in train and the choice of multilingual encoders. ukr-roberta, which was pretrained on Ukrainian only, is kept as a documented weaker baseline.
3. **Location density.** The labelled test-domain sample has 1.23 locations per text, while `val_in` has 0.33 and is 77% empty. Because the metric pools counts over all texts, long posts with many locations dominate it.

Group and time factors: `ru_geo_dataset` has `doc_id`, so sentences from the same document are correlated. Russian rows are used only in train, so no document is split across train and validation. The data has no timestamps, so a time-based split is not possible. The host's `is_valid` flag is used as the in-domain holdout.

## 3. Metric

`comp_metric` normalises each string with `hard_processing`, builds a set per text and pools TP, FP and FN over all texts (micro-F1).

**Strengths**
- It is set-based, so duplicates and order do not matter.
- Lower-casing removes case mismatches.
- It is simple and does not depend on the tokenizer, so models with different tokenizers can be compared directly.

**Weaknesses and edge cases**
- **The punctuation regex is broken.** `r"[{re.escape(string.punctuation)}]"` is missing the `f` prefix. It therefore removes only the literal characters `{ } ( ) .` and the Latin letters `a c e g i n o p r s t u`. Commas, quotes, colons and hyphens are kept. Verified examples: `"Київ,"` → `"київ,"`, `"«Львів»"` → `"«львів»"`, `"New York"` → `"nw yk"`. A prediction with trailing punctuation counts as both an FP and an FN, so our decoder returns exact substrings with punctuation stripped from both ends.
- The metric is pooled over texts, so long posts with many locations dominate the score, and a text where both gold and prediction are empty adds nothing.
- Partial overlap counts as both a false positive and a false negative: predicting `"Яворівського"` for gold `"Яворівського району"` earns zero credit.
- Inflected forms never match (`"Києві"` ≠ `"Київ"`), so the model must copy the exact surface form.
- Digits and one-letter words are removed (`"вул. Шевченка 5"` → `"вул шевченка"`), so different addresses can collide.

**Complementary metrics**
- Precision and recall reported separately. Here they showed that every model over-predicts (precision is the bottleneck, see the thresholds in Section 5).
- Entity-level F1 on BIO tags (seqeval).
- F1 per language (Ukrainian vs Russian texts).

**Alternative metric.** A partial-match (token-overlap) F1 gives credit for partially correct spans. An F1 computed after lemmatising both sides (for example with pymorphy3) would stop penalising inflection, which is the main source of disagreement between annotators in Ukrainian.

**Decoding ceiling check.** We passed gold spans through BIO labels and then back through the decoder with one-hot probabilities, for all three tokenizers. This round trip gives F1 = 1.000 on `val_test` and 0.958 on `val_in`. The remaining gap comes from Ukr-Synth spans that do not align with word boundaries.

## 4. Validation

- **Main CV: `val_in`** (5k, the host's `is_valid` split). It is large enough for stable comparisons and the same for every run. The threshold and the merge strategy are chosen on it.
- **`val_test`** (26 test-domain texts). We report it but never select on it alone, because a single missed location moves its F1 by several points.
- **Public LB** is the only reliable signal from the test domain.

**Adversarial validation (same encoder).** We took mean-pooled `xlm-roberta-base` embeddings (first 256 tokens) of 477 test texts and 477 texts from the other set, then trained logistic regression with 5-fold cross-validation.

| Pair | ROC AUC |
|---|---|
| train vs test | 0.987 |
| val_in vs test | 0.988 |

The classifier separates test from both train and `val_in` almost perfectly, so test is a different domain.

**How CV relates to LB.** We checked this on all six single-model runs:
- **Level.** LB is about 0.28 below `val_in` for every run (range 0.258–0.305). This gap comes from domain shift, not overfitting, because `val_in` is an untouched holdout from the source domain.
- **Threshold.** Threshold decisions transfer. R1 with the `val_in`-tuned threshold 0.80 scores 0.6062 on LB, and the same model at 0.50 scores 0.5777 (+0.029). Models over-predict in both domains, so a high threshold helps in both.
- **Ranking.** Run rankings do not transfer. The Spearman correlation between `val_in` F1 and Public LB across the six runs is **−0.66**. The run with the lowest `val_in` (R4, low LR and high weight decay) has the highest LB, and the run with the highest `val_in` (R1) is fifth on LB. The runs differ by less than 0.015 on `val_in`, and on the shifted domain what matters is how strongly a model fits the source style.

Conclusion: under this shift, `val_in` is useful for tuning decoding and for catching broken runs, but not for choosing between similar models. A labelled sample from the test domain several hundred texts large would be the right validation set.

## 5. Experiments

Shared settings: batch size 32, 10% warmup, fp16 AMP (fp32 master weights), train `max_len` 128, inference `max_len` 512 with a sliding window, evaluation on `val_in` after each epoch with the competition F1 (threshold 0.5, `bio` decoding), no checkpoints, seed 42. Predictions come from the final epoch. Because of the time budget, R2–R4 were trained for 2 epochs; compare them with R1 using the epoch-2 column.

Decoding: P(LOC) = P(B) + P(I). Spans are expanded to whole words and punctuation is stripped from both ends.
- `bio`: a new entity starts when P(B) > P(I) or the previous token is not a location.
- `contiguous`: all adjacent location tokens are merged.

The threshold is tuned over 0.30–0.90 (step 0.05) for both strategies on `val_in`, with `val_test` used to break ties.

| Run | Model | Optimizer / scheduler | LR / WD | Epochs | val_in F1 ep1 | ep2 | ep3 | Best decoding | val_in F1 (tuned) | val_test F1 (tuned) | Public LB | Private LB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | XLM-R base | AdamW / linear | 3e-5 / 0.01 | 3 | 0.8647 | 0.8719 | 0.8886 | bio, 0.80 | **0.9009** | 0.7073 | 0.6062 | |
| R1@0.5 | (same model) | – | – | – | – | – | – | bio, 0.50 | 0.8886 | 0.6829 | 0.5777 | |
| R2 | XLM-R base | AdamW / cosine | 3e-5 / 0.01 | 2 | 0.8626 | 0.8837 | – | bio, 0.85 | 0.8966 | 0.7073 | 0.6205 | |
| R3 | XLM-R base | Adafactor / linear | 5e-5 / 0.01 | 2 | **0.8673** | **0.8849** | – | bio, 0.85 | 0.8961 | 0.7160 | 0.6149 | |
| R4 | XLM-R base | AdamW / linear | 1e-5 / 0.05 | 2 | 0.8625 | 0.8753 | – | bio, 0.80 | 0.8893 | 0.7059 | **0.6316** | |
| R5 | mDeBERTa-v3 base | AdamW / linear | 3e-5 / 0.01 | 3 | 0.8601 | 0.8689 | 0.8811 | bio, 0.70 | 0.8869 | **0.7654** | 0.6158 | |
| R6 | ukr-roberta base | AdamW / linear | 3e-5 / 0.01 | 3 | 0.8498 | 0.8601 | 0.8782 | bio, 0.90 | 0.8975 | 0.7143 | 0.5921 | |
| E1 | Vote ≥2 of {R1, R5, R6} | – | – | – | – | – | – | per-model tuned | **0.9073** | 0.7595 | 0.6303 | |
| E2 | Vote ≥2 of {R4, R5, R2} | – | – | – | – | – | – | per-model tuned | 0.8976 | 0.7500 | **0.6368** | |

If the competition is still running, Private LB stays blank until it closes.

**Threshold × merge grid (R1, `val_in` / `val_test` F1)**

| thr | bio | contiguous | bio (val_test) | contiguous (val_test) |
|---|---|---|---|---|
| 0.30 | 0.8797 | 0.8715 | 0.6588 | 0.6988 |
| 0.40 | 0.8844 | 0.8761 | 0.6747 | 0.6747 |
| 0.50 | 0.8886 | 0.8802 | 0.6829 | 0.6829 |
| 0.60 | 0.8961 | 0.8873 | 0.6988 | 0.6988 |
| 0.70 | 0.8988 | 0.8897 | 0.7073 | 0.7073 |
| **0.80** | **0.9009** | 0.8917 | 0.7073 | 0.7073 |
| 0.90 | 0.9003 | 0.8911 | 0.7250 | 0.7250 |

- `bio` beats `contiguous` at every threshold and for every run, by about 0.008 F1. `contiguous` glues together neighbouring locations, as in lists like `"Харків Суми"`.
- F1 rises up to a threshold of 0.80–0.90 for all models, which means the models over-predict locations. A likely cause is the train set, where 61.5% of texts contain locations because of the matched sampling, while in `val_in` only 23% do.
- For R6 the optimum lies at the edge of the grid (0.90), but the curve is flat above 0.85.

**Optimizer and scheduler (XLM-R, compared at epoch 2).**
- Adafactor with a higher LR converges fastest: 0.8673 → 0.8849, the best at both epochs, without storing Adam moments.
- Cosine and linear schedules end at almost the same point when both decay over the same number of epochs. R2's lead over R1 at epoch 2 comes only from R2's LR having already decayed.
- A lower LR with higher weight decay (R4) converges slowest and has the lowest `val_in` (0.8893). On LB, however, it is the best model (0.6316), because it fits the news-sentence style less tightly and transfers better.
- After threshold tuning, all variants are within 0.012 on `val_in`. Threshold tuning (+0.012 on `val_in`, +0.029 on LB for R1) and domain shift matter more than the optimizer choice.

**Encoders.**
- XLM-R base is the strongest on `val_in` and, regularised, also on LB.
- mDeBERTa-v3 is the lowest on `val_in` but the best on `val_test` (0.765) and third on LB.
- ukr-roberta matches XLM-R on the almost purely Ukrainian `val_in` (0.8975) but is the worst on LB (0.5921), as expected for a Ukrainian-only model on test data that is about 7% Russian. It also scores worst at epoch 1 (0.8498).

**Loss curves and gradient flow** (W&B): [insert panels: `train/loss` + `eval/loss` for all runs; `grad/embeddings`, `grad/layer_00…11`, `grad/classifier` for R1 and R4]. Observations: [e.g. "gradient norms are largest in the classifier and upper layers during warmup and settle after ~500 steps; embedding gradients stay smallest; R4's norms are lower and smoother; no exploding or vanishing gradients"].

## 6. Ensemble

The models use different tokenizers, so they cannot be averaged token by token. We compared two ways to combine them, both chosen offline on `val_in`:
- **Word-level mean.** Each run's token P(LOC) is mapped to `\w+` words, averaged across runs with equal weights, thresholded (threshold tuned on `val_in`), and adjacent words are merged.
- **Vote.** Each run decodes with its own tuned threshold and strategy, and a location is kept when at least 2 of the 3 runs predict it.

| Ensemble | Members | Mean: val_in / val_test | Vote ≥2: val_in / val_test | Submitted | Public LB |
|---|---|---|---|---|---|
| E1 (rule: best XLM-R by `val_in` + mDeBERTa + ukr-roberta) | R1, R5, R6 | 0.8778 / 0.6588 | **0.9073 / 0.7595** | vote | 0.6303 |
| E2 (chosen with LB in view: ukr-roberta replaced) | R4, R5, R2 | 0.8726 / 0.6747 | 0.8976 / 0.7500 | vote | **0.6368** |

- **The mean is worse than any single model.** At the word level the B/I boundaries and each model's own tuned threshold are lost, and averaging probabilities from models with different calibration blurs confident predictions.
- **Voting improves on single models.** It keeps each model's best decoder and removes isolated false positives, which helps precision, the bottleneck here. E1 is the only configuration that beats the best single model on both `val_in` and `val_test`. On LB it gains +0.014 over its best member.
- E2 is the best overall submission, but its members were chosen after seeing single-model LB scores, so its Public score may be optimistic. Private LB will show whether this is overfitting to the Public split.

Sanity check before submitting: the mean number of predicted locations per test text was 1.64 for E1 and 1.69 for E2, against 1.60–1.76 for single models. CSV files were re-read and validated (477 rows, JSON lists).

## 7. Conclusions

Reference points from the 2025 edition of this competition (same data): host RNN baseline 0.562, host BERT baseline 0.648, best student 0.664, host best 0.690.

- **Adequacy.** The best submission (0.6368) clearly beats the RNN baseline but falls 0.011 short of the BERT baseline from 2025. The model is adequate on the source domain (`val_in` F1 0.90) but not yet on Telegram posts. The limit is the domain gap (adversarial AUC 0.987, CV−LB gap about 0.28), not model capacity: all six configurations reach 0.59–0.63 on LB.
- **What worked:** a high decision threshold (+0.029 LB), regularisation (low LR and higher weight decay, the best single model), and voting across architectures.
- **What did not work:**
  - Word-level probability averaging, which was worse than single models.
  - ukr-roberta on mixed-language test data.
  - Using `val_in` to rank models: its Spearman correlation with LB is −0.66.
- **Engineering issues:**
  - transformers v5 removed `warmup_ratio` (replaced by fractional `warmup_steps`).
  - mDeBERTa-v3 crashed with `Attempting to unscale FP16 gradients`, because v5 loads the checkpoint in its stored fp16 dtype. Fixed with `dtype=float32`.
  - Kaggle notebooks do not allow `!cmd &`, so the two GPU queues run through `subprocess.Popen`.
- **With more time:**
  - Train on Telegram-like text: concatenate sentences into longer pseudo-posts, and pseudo-label the 477 test posts or other public Telegram channels.
  - Adversarial reweighting of train rows toward the test domain.
  - Early stopping or checkpoint averaging, since less fitting transferred better.
  - XLM-R-large.
  - Larger train subsets and k-fold CV.
  - Adding the Lab 3 RNN to the vote.


Tools: Claude (claude.ai)
https://claude.ai/share/016725f8-6f09-4dc3-8061-512af3a19ac3
https://claude.ai/share/67419507-231c-4716-9725-5e771c46160b
https://claude.ai/share/50d0d255-4670-45f2-82a2-fde6913409f7
