import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .decision import aggregate_by_group, apply_bias, evaluate_probs
from .metrics import NUM_LABELS

PROB_COLS = [f"p{k}" for k in range(NUM_LABELS)]


def load_run(run, filename):
    # A run folder holds seeds and/or folds: averaging by id merges seeds and concatenates folds.
    paths = sorted(Path(run).glob(f"*/{filename}"))
    if not paths:
        raise FileNotFoundError(f"no {filename} under {run}")
    df = pd.concat([pd.read_csv(p, dtype={"id": str, "prompt_id": str}) for p in paths])
    meta = df.drop(columns=PROB_COLS).drop_duplicates("id").set_index("id")
    return meta.join(df.groupby("id")[PROB_COLS].mean()).reset_index().sort_values("id", ignore_index=True)


def blend(runs, filename, weights):
    frames = [load_run(r, filename) for r in runs]
    for f in frames[1:]:
        if not f["id"].equals(frames[0]["id"]):
            raise ValueError(f"{filename}: runs cover different ids")
    out = frames[0].copy()
    out[PROB_COLS] = sum(w * f[PROB_COLS].to_numpy() for w, f in zip(weights, frames)) / sum(weights)
    return out


def write_submission(blind, labels, path):
    assert len(labels) == len(blind) and set(np.unique(labels)) <= set(range(NUM_LABELS))
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("predictions.csv", pd.DataFrame({"id": blind["id"], "label": labels}).to_csv(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run folders, e.g. runs/xlmr_large")
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--blind", default="devtest")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--agg", default="logmean", choices=["logmean", "mean"])
    parser.add_argument("--bias", nargs=NUM_LABELS, type=float, help="fixed offsets instead of fitting on eval")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    weights = args.weights or [1.0] * len(args.runs)

    bias = np.array(args.bias) if args.bias else None
    if bias is None:
        ev = blend(args.runs, "eval_probs.csv", weights)
        report = evaluate_probs(ev[PROB_COLS].to_numpy(), ev["label"], ev["form"], ev["prompt_id"], args.agg)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in report.items()}, indent=1))
        bias = np.array(report["bias"])

    blind = blend(args.runs, f"{args.blind}_probs.csv", weights)
    expected = pd.read_csv(Path(args.data_dir) / f"{args.blind}.csv", dtype={"id": str})["id"]
    assert set(blind["id"]) == set(expected), "blind predictions do not cover the blind file"
    pooled = aggregate_by_group(blind[PROB_COLS].to_numpy(), blind["prompt_id"], args.agg)
    labels = apply_bias(pooled, bias)
    print("bias", bias.tolist(), "| predicted label shares", np.bincount(labels, minlength=NUM_LABELS) / len(labels))
    if args.out:
        write_submission(blind, labels, args.out)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
