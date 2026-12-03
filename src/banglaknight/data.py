import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .metrics import FORMS, NUM_LABELS


def load_split(path):
    df = pd.read_csv(path, dtype={"id": str, "prompt_id": str, "form": str, "text": str}, keep_default_na=False)
    assert {"id", "prompt_id", "form", "text"} <= set(df.columns), f"{path}: missing columns"
    assert set(df["form"]) <= set(FORMS), f"{path}: unknown forms"
    assert not df["id"].duplicated().any(), f"{path}: duplicated ids"
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
        assert df["label"].between(0, NUM_LABELS - 1).all(), f"{path}: bad labels"
        assert (df.groupby("prompt_id")["label"].nunique() == 1).all(), f"{path}: prompt with mixed labels"
    return df


def make_normalizer(mode):
    if mode == "none":
        return lambda s: s
    if mode == "nfkc":
        return lambda s: unicodedata.normalize("NFKC", s).strip()
    if mode == "banglabert":
        from normalizer import normalize  # pip install git+https://github.com/csebuetnlp/normalizer
        return normalize
    raise ValueError(f"unknown normalize mode: {mode}")


def assign_folds(df, n_folds, seed):
    prompts = df.drop_duplicates("prompt_id").reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, idx) in enumerate(skf.split(prompts, prompts["label"], prompts["prompt_id"])):
        fold_of.update(dict.fromkeys(prompts["prompt_id"].iloc[idx], k))
    return df["prompt_id"].map(fold_of).to_numpy()


def subsample_prompts(df, n, seed):
    keep = df["prompt_id"].drop_duplicates().sample(n=min(n, df["prompt_id"].nunique()), random_state=seed)
    return df[df["prompt_id"].isin(keep)].reset_index(drop=True)


def build_splits(cfg):
    data_dir = Path(cfg.data_dir)
    train, dev = load_split(data_dir / "train.csv"), load_split(data_dir / "dev.csv")
    if cfg.split == "dev":
        train_df, eval_df = train, dev
    elif cfg.split == "cv":
        pool = pd.concat([train, dev], ignore_index=True)
        fold = assign_folds(pool, cfg.n_folds, cfg.fold_seed)
        train_df, eval_df = pool[fold != cfg.fold], pool[fold == cfg.fold]
    elif cfg.split == "full":
        train_df, eval_df = pd.concat([train, dev], ignore_index=True), None
    else:
        raise ValueError(f"unknown split: {cfg.split}")
    if cfg.max_prompts:
        train_df = subsample_prompts(train_df, cfg.max_prompts, cfg.seed)
        eval_df = None if eval_df is None else subsample_prompts(eval_df, cfg.max_prompts, cfg.seed)
    return train_df.reset_index(drop=True), None if eval_df is None else eval_df.reset_index(drop=True)


def join_forms(df):
    wide = df.pivot(index="prompt_id", columns="form", values="text").reindex(columns=list(FORMS))
    joint = pd.DataFrame({"id": wide.index, "prompt_id": wide.index, "form": "joint",
                          "text": ["\n".join(f"{fm}: {t}" for fm, t in zip(FORMS, row)) for row in wide.to_numpy()]})
    if "label" in df:
        joint["label"] = df.groupby("prompt_id")["label"].first().reindex(wide.index).to_numpy()
    return joint.reset_index(drop=True)


class Encoded:
    def __init__(self, df, tokenizer, max_len, normalize):
        self.df = df.reset_index(drop=True)
        texts = [normalize(t) for t in self.df["text"]]
        self.input_ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]
        self.lengths = np.array([len(x) for x in self.input_ids])
        self.labels = self.df["label"].to_numpy() if "label" in self.df else None
        self.group = pd.factorize(self.df["prompt_id"])[0]
        self.truncated = float((self.lengths >= max_len).mean())

    def __len__(self):
        return len(self.input_ids)

    def batch(self, idx, pad_id, device):
        width = self.lengths[idx].max()
        input_ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            input_ids[row, : self.lengths[i]] = torch.tensor(self.input_ids[i])
            mask[row, : self.lengths[i]] = 1
        out = {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}
        if self.labels is not None:
            out["labels"] = torch.as_tensor(self.labels[idx], device=device)
            out["group"] = torch.as_tensor(pd.factorize(self.group[idx])[0], device=device)
        return out


def train_batches(enc, prompts_per_batch, rng, bucket=50, max_tokens=0):
    # Whole prompts per batch (all three forms together); prompts are length-sorted within random
    # buckets to cut padding, then the batches are shuffled. With max_tokens, a batch takes prompts
    # until rows x longest row would exceed the budget, so short prompts get large batches.
    groups = list(pd.Series(np.arange(len(enc))).groupby(enc.group).apply(np.array))
    longest = np.array([enc.lengths[g].max() for g in groups])
    order = rng.permutation(len(groups))
    size = 1000 if max_tokens else prompts_per_batch * bucket
    batches = []
    for start in range(0, len(order), size):
        chunk = order[start : start + size]
        chunk = chunk[np.argsort(-longest[chunk], kind="stable")]
        current, rows, width = [], 0, 0
        for j in chunk:
            full = len(current) == prompts_per_batch if not max_tokens else \
                max(width, longest[j]) * (rows + len(groups[j])) > max_tokens
            if current and full:
                batches.append(np.concatenate(current))
                current, rows, width = [], 0, 0
            current.append(groups[j])
            rows, width = rows + len(groups[j]), max(width, longest[j])
        batches.append(np.concatenate(current))
    return [batches[i] for i in rng.permutation(len(batches))]


def eval_batches(enc, max_tokens):
    batch, width = [], 0
    for i in np.argsort(enc.lengths, kind="stable"):
        width = max(width, enc.lengths[i])
        if batch and width * (len(batch) + 1) > max_tokens:
            yield np.array(batch)
            batch, width = [], enc.lengths[i]
        batch.append(i)
    if batch:
        yield np.array(batch)
