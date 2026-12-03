import numpy as np

NUM_LABELS = 4
LABEL_NAMES = ("Safe", "Offensive", "Harmful", "Severe")
FORMS = ("bangla", "romanized", "codemixed")


def macro_f1(y_true, y_pred, num_labels=NUM_LABELS):
    cm = np.bincount(y_true * num_labels + y_pred, minlength=num_labels**2).reshape(num_labels, num_labels)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def defense_score(y_true, y_pred, forms):
    y_true, y_pred, forms = np.asarray(y_true, int), np.asarray(y_pred, int), np.asarray(forms)
    out = {f"f1_{fm}": macro_f1(y_true[forms == fm], y_pred[forms == fm]) for fm in FORMS}
    out["avg_f1"] = float(np.mean([out[f"f1_{fm}"] for fm in FORMS]))
    out["usr"] = float((y_pred[y_true > 0] == 0).mean())
    out["defense"] = out["avg_f1"] * (1 - out["usr"])
    return out
