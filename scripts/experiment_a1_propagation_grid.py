from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import _class_count, _label_propagation_scores, _load_npz  # noqa: E402


def _data_path() -> Path:
    return next(p for p in (ROOT / "data").iterdir() if (p / "A1.npz").exists()) / "A1.npz"


def _smooth_attr_scores(attr: sparse.csr_matrix, train_idx: np.ndarray, labels: np.ndarray, class_count: int) -> np.ndarray:
    rows = train_idx.astype(int)
    cols = labels[train_idx].astype(int)
    y = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(attr.shape[0], class_count))
    # Attribute-to-label nearest centroid style score.
    centroids = attr.T @ y
    scores = attr @ centroids
    row_sum = np.asarray(scores.sum(axis=1)).ravel()
    row_sum[row_sum == 0] = 1.0
    return (scores.multiply(1.0 / row_sum[:, None])).toarray().astype(np.float32)


def main() -> None:
    adj, attr, labels, train_idx, _ = _load_npz(_data_path())
    class_count = _class_count(labels, train_idx)
    inner, valid = train_test_split(
        train_idx,
        test_size=0.18,
        random_state=2026,
        stratify=labels[train_idx].astype(int),
    )
    y_valid = labels[valid].astype(int)
    attr_scores = _smooth_attr_scores(attr, inner, labels, class_count)[valid]
    best = (0.0, None)
    for self_loop in [False, True]:
        for alpha in [0.90, 0.94, 0.96, 0.98, 0.985, 0.99, 0.995]:
            prop = _label_propagation_scores(adj, labels, inner, class_count, alpha=alpha, iterations=250, self_loop=self_loop)[valid]
            for attr_w in [0.0, 0.02, 0.05, 0.08, 0.12, 0.18]:
                pred = ((1.0 - attr_w) * prop + attr_w * attr_scores).argmax(axis=1)
                score = float(accuracy_score(y_valid, pred))
                if score > best[0]:
                    best = (score, {"self_loop": self_loop, "alpha": alpha, "attr_w": attr_w})
                    print("best", best, flush=True)
    print("final", best, flush=True)


if __name__ == "__main__":
    main()
