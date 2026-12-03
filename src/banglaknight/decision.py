import numpy as np
import pandas as pd

from .metrics import NUM_LABELS, defense_score

EPS = 1e-9
GRID = np.linspace(-3, 3, 61)


def aggregate_by_group(probs, groups, method="logmean"):
    df = pd.DataFrame(np.log(probs + EPS) if method == "logmean" else probs)
    pooled = df.groupby(np.asarray(groups)).transform("mean").to_numpy()
    if method == "logmean":
        pooled = np.exp(pooled)
        pooled /= pooled.sum(1, keepdims=True)
    return pooled


def apply_bias(probs, bias):
    return (np.log(probs + EPS) + bias).argmax(1)


def fit_bias(probs, y_true, forms, grid=GRID, rounds=3):
    # Coordinate ascent on log-space class offsets; the last class stays at 0 since argmax is shift-invariant.
    logp = np.log(probs + EPS)
    bias = np.zeros(NUM_LABELS)
    best = defense_score(y_true, logp.argmax(1), forms)["defense"]
    for _ in range(rounds):
        start = best
        for c in range(NUM_LABELS - 1):
            scores = []
            for v in grid:
                bias_c = bias.copy()
                bias_c[c] = v
                scores.append(defense_score(y_true, (logp + bias_c).argmax(1), forms)["defense"])
            scores = np.array(scores)
            ties = np.flatnonzero(scores >= scores.max() - 1e-12)
            bias[c] = grid[ties[np.abs(grid[ties]).argmin()]]
            best = scores.max()
        if best <= start + 1e-12:
            break
    return bias, float(best)


def crossfit_score(probs, y_true, forms, groups, n_splits=2, seed=0):
    # Honest estimate of the tuned score: offsets are fit on some prompts and scored on the others.
    y_true, forms, groups = map(np.asarray, (y_true, forms, groups))
    uniq, gid = np.unique(groups, return_inverse=True)
    fold = np.random.default_rng(seed).permutation(len(uniq))[gid] % n_splits
    pred = np.empty(len(y_true), int)
    for k in range(n_splits):
        bias, _ = fit_bias(probs[fold != k], y_true[fold != k], forms[fold != k])
        pred[fold == k] = apply_bias(probs[fold == k], bias)
    return defense_score(y_true, pred, forms)["defense"]


def evaluate_probs(probs, y_true, forms, groups, agg="logmean"):
    raw = defense_score(y_true, probs.argmax(1), forms)
    pooled = aggregate_by_group(probs, groups, agg)
    bias, tuned = fit_bias(pooled, y_true, forms)
    report = {f"raw_{k}": v for k, v in raw.items()}
    report.update({f"agg_{k}": v for k, v in defense_score(y_true, pooled.argmax(1), forms).items()})
    report["tuned_defense"] = tuned
    report["crossfit_defense"] = crossfit_score(pooled, y_true, forms, groups)
    report["bias"] = bias.round(2).tolist()
    report["form_agreement"] = float(pd.Series(probs.argmax(1)).groupby(np.asarray(groups)).nunique().eq(1).mean())
    return report
