# Experiments

Dev Defense Score; models trained on `train.csv`, scored on `dev.csv`.
raw = argmax per row · agg = argmax after pooling the 3 forms (logmean) · tuned = agg + offsets fit on dev (optimistic) · crossfit = offsets fit on half of dev, scored on the other half

## E1 · BanglaBERT, first run (2026-11-10)

`configs/banglabert.yaml`, normalize=nfkc, max_len 512, 5 epochs, 4 prompts x 2 accum, lr 3e-5, seed 42. 2.5 min/epoch on an RTX 5060 Laptop (8 GB), 3.3 GB peak.

| epoch | raw | agg | tuned | crossfit |
|---|---|---|---|---|
| 1 | 0.664 | 0.694 | 0.726 | 0.713 |
| 2 | 0.693 | 0.720 | 0.743 | 0.736 |
| 3 | 0.677 | 0.712 | 0.753 | 0.747 |
| 4 | 0.725 | **0.759** | 0.766 | 0.758 |
| 5 | 0.718 | 0.755 | 0.771 | **0.760** |

A launch bug overwrote this run's dev probabilities, so it was rerun as E1b (same seed).

## E1b · BanglaBERT rerun (same config); best epoch chosen by crossfit

| epoch | raw | agg | tuned | crossfit |
|---|---|---|---|---|
| 1 | 0.666 | 0.693 | 0.725 | 0.713 |
| 2 | 0.692 | 0.720 | 0.745 | 0.734 |
| 3 | 0.675 | 0.708 | 0.754 | 0.745 |
| 4 | 0.727 | 0.761 | 0.766 | 0.755 |
| 5 | 0.717 | 0.756 | 0.768 | **0.765** |

Run-to-run noise at the same seed is about ±0.003, so treat gains under about 0.005 as noise.

Best epoch 5, offsets [-2.2, 0.4, 2.5, 0]:

| | bangla F1 | romanized F1 | codemixed F1 | avg F1 | USR | Defense |
|---|---|---|---|---|---|---|
| raw | 0.785 | 0.730 | 0.750 | 0.755 | 5.1% | 0.717 |
| agg | 0.786 | 0.786 | 0.786 | 0.786 | 3.8% | 0.756 |
| agg + tuned offsets | 0.781 | 0.781 | 0.781 | 0.781 | 1.7% | 0.768 |

Confusion, in prompts (agg + tuned offsets); rows are true labels, columns are predictions:

| | Safe | Off | Harm | Sev |
|---|---|---|---|---|
| Safe | 534 | 30 | 88 | 46 |
| Off | 4 | 256 | 29 | 25 |
| Harm | 11 | 8 | 454 | 65 |
| Sev | 8 | 11 | 129 | 351 |

Findings:
- Romanized is the weakest form (−5.5 F1 vs bangla). Raw predictions agree across all 3 forms for only 72% of prompts.
- The largest error is the Harmful/Severe boundary (194 prompts). Next is Safe flagged as unsafe (134), which is the deliberate cost of a low USR.
- The offsets are large (Safe −2.2, Harmful +2.5), so the plain CE model is poorly matched to the metric. Cost-aware training (`usr_weight`, `class_weight_power`) should help.
- On devtest, this model predicts only 15% Safe, against 27% on dev. Either the devtest label mix differs or the offsets carry over badly. The leaderboard score will tell which.

Submission: `submissions/banglabert_dev_seed42.zip`

Notes:
- Pooling the 3 forms is worth +3–4 points at every epoch. The tuned offsets add another +1–4 (smaller as the model gets better).
- The model is still improving at epoch 5, so the starter notebook's 2 epochs is too short.

## Leaderboard (devtest, Development phase)

| date | submission | dev crossfit | devtest Defense | devtest Avg F1 | devtest USR | rank |
|---|---|---|---|---|---|---|
| 2026-11-10 | banglabert_dev_seed42 (E1b) | 0.765 | **0.707** | 0.722 | 2.08% | 25 / 33 |

Gap of −6 points, almost all of it in F1. A dev-vs-devtest adversarial classifier gets AUC 0.62, versus 0.57 for train vs dev, so devtest is drawn from a somewhat different distribution. Without offsets the model predicts 21% Safe / 24% Offensive on devtest, versus 31% / 15% on dev. The dev-tuned offsets (Harmful +2.5) probably carry over badly.

## E2 · Classical baselines (TF-IDF char 1–5 + word 1–2, class_weight=balanced)

| model | agg | crossfit | offsets |
|---|---|---|---|
| LR C=1 | 0.697 | 0.697 | [0.1, −0.2, 0.2] |
| LR C=4 | 0.698 | 0.699 | [−0.4, −0.7, 0] |
| LR C=16 | 0.688 | 0.704 | [−1.0, −0.8, 0.2] |

About 2 min each on the CPU. Only about 6 points behind BanglaBERT, with small offsets, so the probabilities are better calibrated. The SVM runs were interrupted.

## Training changes after E1

- Warmup, then cosine decay over `decay_epochs` to `min_lr_ratio`, then held there. Early stopping no longer cuts a run off at a high lr.
- `patience` (counted in evals) and `evals_per_epoch`.
- `llrd`: layer-wise lr decay for full fine-tuning.
- LoRA / 4-bit path (`lora_r`, `load_in_4bit`) for LLM classifiers.
- Best-weights snapshot holds only trainable params.

## E3 · XLM-R-large (2026-11-10)

`configs/xlmr_large.yaml`: lr 2e-5 (head 1e-4), llrd 0.95, warmup 10%, cosine over 5 epochs to 5%, up to 8 epochs, patience 3 at 2 evals/epoch, batch_tokens 4096 (about 23 prompts per step, 356 steps per epoch), frozen embeddings (304M of 560M trained), grad checkpointing. About 4 min per half-epoch including eval, 5.9 GB peak. Early-stopped at epoch 6.0; best was epoch 4.5.

| epoch | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | **4.5** | 5.0 | 5.5 | 6.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agg | 0.477 | 0.675 | 0.707 | 0.733 | 0.750 | 0.773 | 0.766 | 0.775 | **0.778** | 0.776 | 0.770 | 0.768 |
| crossfit | 0.604 | 0.723 | 0.735 | 0.750 | 0.752 | 0.781 | 0.782 | 0.783 | **0.791** | 0.784 | 0.778 | 0.781 |

Best epoch, offsets [−1.0, −0.4, 0.1, 0]:

| | bangla F1 | romanized F1 | codemixed F1 | avg F1 | USR | Defense |
|---|---|---|---|---|---|---|
| raw | 0.803 | 0.732 | 0.790 | 0.775 | 5.6% | 0.732 |
| agg | 0.808 | 0.808 | 0.808 | 0.808 | 3.8% | 0.778 |
| agg + tuned (crossfit) | | | | | | 0.791 |

Findings:
- +2.6 crossfit over BanglaBERT. The gain is largest on codemixed (+4.0 raw F1). Romanized is still the weakest raw form.
- The offsets are much smaller than BanglaBERT's (Harmful +0.1 vs +2.5), so this model should carry over to devtest better.

## E4 · Ensemble XLM-R-large + BanglaBERT (equal weights, average of probs)

| | agg | tuned | crossfit | offsets |
|---|---|---|---|---|
| xlmr_large | 0.778 | 0.793 | 0.791 | [−1.0, −0.4, 0.1] |
| xlmr_large + banglabert | **0.791** | **0.802** | 0.781 | [−0.1, −0.4, 0.8] |

The ensemble wins on agg and tuned but loses on crossfit, which points to crossfit noise (2 halves of about 1,000 prompts each, so about ±0.01). The devtest leaderboard decides.

Submissions: `submissions/xlmr_large.zip`, `submissions/xlmr_large+banglabert.zip`
