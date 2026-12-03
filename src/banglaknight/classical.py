import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from .data import build_splits, load_split, make_normalizer
from .decision import evaluate_probs
from .train import save_probs


class Features:
    def __init__(self, max_features):
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True,
                                    max_features=max_features)
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                    token_pattern=r"(?u)\b\w+\b", max_features=max_features)

    def fit_transform(self, texts):
        return sp.hstack([self.char.fit_transform(texts), self.word.fit_transform(texts)]).tocsr()

    def transform(self, texts):
        return sp.hstack([self.char.transform(texts), self.word.transform(texts)]).tocsr()


def make_model(kind, C, groups):
    if kind == "lr":
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    if kind == "svm":
        # Calibration folds are grouped by prompt so the three forms of a prompt never straddle a split.
        splits = list(GroupKFold(n_splits=3).split(np.zeros(len(groups)), groups=groups))
        return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=splits, method="sigmoid")
    raise ValueError(f"unknown model: {kind}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lr", "svm"], default="lr")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-features", type=int, default=300000)
    parser.add_argument("--split", default="dev", choices=["dev", "cv", "full"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--blind", nargs="*", default=["devtest.csv"])
    args = parser.parse_args()

    cfg = SimpleNamespace(data_dir=args.data_dir, split=args.split, fold=args.fold, n_folds=5, fold_seed=13,
                          seed=0, max_prompts=0)
    tag = f"fold{args.fold}" if args.split == "cv" else args.split
    run_dir = Path("runs") / f"tfidf_{args.model}_C{args.C:g}" / f"{tag}_seed0"
    run_dir.mkdir(parents=True, exist_ok=True)

    normalize = make_normalizer("nfkc")
    train_df, eval_df = build_splits(cfg)
    start = time.time()
    feats = Features(args.max_features)
    X = feats.fit_transform([normalize(t) for t in train_df["text"]])
    model = make_model(args.model, args.C, train_df["prompt_id"]).fit(X, train_df["label"])
    print(f"{run_dir.parent.name}: {X.shape[1]} features, trained in {time.time() - start:.0f}s")

    if eval_df is not None:
        probs = model.predict_proba(feats.transform([normalize(t) for t in eval_df["text"]]))
        report = evaluate_probs(probs, eval_df["label"], eval_df["form"], eval_df["prompt_id"])
        report["epoch"] = 0
        save_probs(eval_df, probs, run_dir / "eval_probs.csv")
        (run_dir / "summary.json").write_text(json.dumps(report, indent=1))
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in report.items()}))
    for name in args.blind:
        blind = load_split(Path(args.data_dir) / name)
        probs = model.predict_proba(feats.transform([normalize(t) for t in blind["text"]]))
        save_probs(blind, probs, run_dir / f"{Path(name).stem}_probs.csv")


if __name__ == "__main__":
    main()
