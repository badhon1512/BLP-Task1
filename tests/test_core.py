import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from banglaknight.data import Encoded, assign_folds, train_batches
from banglaknight.decision import aggregate_by_group, apply_bias, fit_bias
from banglaknight.losses import consistency_loss, unsafe_as_safe_loss
from banglaknight.metrics import FORMS, defense_score

rng = np.random.default_rng(0)


def fake_rows(n_prompts=200):
    labels = rng.integers(0, 4, n_prompts)
    return pd.DataFrame({
        "id": [f"{i}_{f}" for i in range(n_prompts) for f in FORMS],
        "prompt_id": [str(i) for i in range(n_prompts) for _ in FORMS],
        "form": list(FORMS) * n_prompts,
        "text": ["x " * rng.integers(1, 30) for _ in range(3 * n_prompts)],
        "label": np.repeat(labels, 3),
    })


def notebook_defense(y, pred, forms):
    f1 = np.mean([f1_score(y[forms == f], pred[forms == f], labels=[0, 1, 2, 3], average="macro", zero_division=0)
                  for f in FORMS])
    return f1 * (1 - (pred[y > 0] == 0).mean())


def test_defense_matches_notebook():
    df = fake_rows()
    y, forms = df["label"].to_numpy(), df["form"].to_numpy()
    for pred in (rng.integers(0, 4, len(y)), np.zeros(len(y), int), np.full(len(y), 3), y):
        assert np.isclose(defense_score(y, pred, forms)["defense"], notebook_defense(y, pred, forms))


def test_aggregate_makes_forms_agree():
    df = fake_rows(50)
    probs = rng.dirichlet(np.ones(4), len(df))
    for method in ("mean", "logmean"):
        pooled = aggregate_by_group(probs, df["prompt_id"], method)
        assert np.allclose(pooled.sum(1), 1)
        assert (pd.Series(pooled.argmax(1)).groupby(df["prompt_id"]).nunique() == 1).all()


def test_fit_bias_never_hurts():
    df = fake_rows()
    y = df["label"].to_numpy()
    probs = rng.dirichlet(np.ones(4), len(y)) * 0.5 + np.eye(4)[y] * 0.5
    bias, tuned = fit_bias(probs, y, df["form"])
    assert tuned >= defense_score(y, probs.argmax(1), df["form"])["defense"]
    assert np.isclose(tuned, defense_score(y, apply_bias(probs, bias), df["form"])["defense"])


def test_folds_keep_prompts_together():
    df = fake_rows()
    fold = assign_folds(df, 5, 0)
    assert (pd.Series(fold).groupby(df["prompt_id"]).nunique() == 1).all()
    assert set(fold) == set(range(5))


class CharTokenizer:
    def __call__(self, texts, truncation, max_length):
        return {"input_ids": [list(range(min(len(t), max_length))) for t in texts]}


def test_train_batches_cover_whole_prompts():
    df = fake_rows(101)
    enc = Encoded(df, CharTokenizer(), 16, lambda s: s)
    batches = train_batches(enc, 8, np.random.default_rng(0))
    rows = np.concatenate(batches)
    assert sorted(rows) == list(range(len(df)))
    for b in batches:
        assert (df.iloc[b].groupby("prompt_id").size() == 3).all()


def test_losses():
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    same = torch.randn(2, 4).repeat_interleave(3, 0)
    assert consistency_loss(same, group).abs() < 1e-6
    assert consistency_loss(torch.randn(6, 4), group) > 0
    logits = torch.tensor([[5.0, 0, 0, 0], [-5.0, 0, 0, 0]])
    labels = torch.tensor([1, 1])
    p_safe = torch.softmax(logits, -1)[:, 0]
    assert torch.isclose(unsafe_as_safe_loss(logits, labels), -(1 - p_safe).log().mean())


def test_scheduler_warmup_cosine_floor():
    from banglaknight.train import Config, build_scheduler
    cfg = Config(epochs=10, decay_epochs=4, warmup_ratio=0.25, min_lr_ratio=0.1)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, cfg, steps_per_epoch=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == 0 and np.isclose(lrs[10], 1.0)
    assert (np.diff(lrs[10:41]) <= 1e-12).all()
    assert np.allclose(lrs[40:], 0.1)


def test_layer_lr_decays_downward():
    from banglaknight.train import Config, layer_lr
    cfg = Config(lr=1.0, llrd=0.5)
    top, bottom = layer_lr("encoder.layer.11.attention.w", cfg, 12), layer_lr("encoder.layer.0.attention.w", cfg, 12)
    assert np.isclose(top, 0.5) and np.isclose(bottom, 0.5**12)
    assert layer_lr("embeddings.word_embeddings.weight", cfg, 12) < bottom


def test_token_budget_batches():
    df = fake_rows(101)
    enc = Encoded(df, CharTokenizer(), 64, lambda s: s)
    batches = train_batches(enc, 8, np.random.default_rng(0), max_tokens=200)
    assert sorted(np.concatenate(batches)) == list(range(len(df)))
    for b in batches:
        assert (df.iloc[b].groupby("prompt_id").size() == 3).all()
        assert len(b) == 3 or len(b) * enc.lengths[b].max() <= 200
