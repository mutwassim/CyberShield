"""Detection-quality metrics (FR-15): binary (attack vs normal) and per family."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ..data.schema import FAMILIES


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary metrics (any attack family = positive) plus multi-class metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    # --- binary: attack (family != BENIGN) vs normal --------------------------
    is_attack, flagged = y_true != 0, y_pred != 0
    tp = int((is_attack & flagged).sum())
    fp = int((~is_attack & flagged).sum())
    tn = int((~is_attack & ~flagged).sum())
    fn = int((is_attack & ~flagged).sum())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)

    # --- multi-class: per attack family ----------------------------------------
    labels = list(range(len(FAMILIES)))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                       zero_division=0)
    present = support > 0
    return {
        "n": int(y_true.size),
        "binary": {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                   "accuracy": _ratio(tp + tn, y_true.size),
                   "precision": precision, "recall": recall,
                   "f1": _ratio(2 * precision * recall, precision + recall),
                   "fpr": _ratio(fp, fp + tn)},
        "multiclass": {
            "accuracy": float((y_true == y_pred).mean()) if y_true.size else 0.0,
            "macro_f1": float(f[present].mean()) if present.any() else 0.0,
            "per_class": {FAMILIES[c]: {"precision": float(p[c]), "recall": float(r[c]),
                                        "f1": float(f[c]), "support": int(support[c])}
                          for c in labels},
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def metrics_markdown(m: dict, title: str = "Detection quality") -> str:
    """Render ``compute_metrics`` output as Markdown tables."""
    b, mc = m["binary"], m["multiclass"]
    lines = [f"### {title}", "",
             f"Evaluated flows: **{m['n']:,}**", "",
             "| Binary (attack vs normal) | Value |", "|---|---|",
             f"| Accuracy | {b['accuracy']:.4f} |",
             f"| Precision | {b['precision']:.4f} |",
             f"| Recall (detection rate) | {b['recall']:.4f} |",
             f"| F1 | {b['f1']:.4f} |",
             f"| False-positive rate | {b['fpr']:.4f} |",
             f"| TP / FP / TN / FN | {b['tp']} / {b['fp']} / {b['tn']} / {b['fn']} |", "",
             f"Multi-class accuracy **{mc['accuracy']:.4f}**, "
             f"macro-F1 **{mc['macro_f1']:.4f}**", "",
             "| Family | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for name, v in mc["per_class"].items():
        if v["support"]:
            lines.append(f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | "
                         f"{v['f1']:.3f} | {v['support']} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
              "| | " + " | ".join(FAMILIES) + " |", "|---" * (len(FAMILIES) + 1) + "|"]
    for name, row in zip(FAMILIES, mc["confusion"], strict=True):
        lines.append(f"| **{name}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"
