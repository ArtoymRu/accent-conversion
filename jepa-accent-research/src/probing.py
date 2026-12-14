"""One held-out speaker per L1. Feature order is L1, speaker, prompt, layer, channel."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, silhouette_score
from .transport import gaussian_map
from .metrics import conversion


def split(x, fold):
    return np.delete(x, fold, axis=1), x[:, fold]


def evaluate(features, cfg):
    labels = cfg["accents"]
    n = len(labels)
    for index, layer in enumerate(cfg["layers"]):
        for fold in range(4):
            train, test = split(features[:, :, :, index].astype(float), fold)
            flat = train.reshape(-1, train.shape[-1])
            dim = min(cfg["dimensions"], len(flat) - 1, flat.shape[1])
            pca = PCA(dim, svd_solver="full").fit(flat)
            scale = np.sqrt(pca.explained_variance_.mean())
            if not scale > 0:
                raise ValueError("Constant embeddings")
            x = pca.transform(flat) / scale
            z = pca.transform(test.reshape(-1, flat.shape[1])) / scale
            y = np.repeat(np.arange(n), len(x) // n)
            truth = np.repeat(np.arange(n), len(z) // n)
            probe = LogisticRegression(C=cfg["C"], max_iter=2000).fit(x, y)
            pred = probe.predict(z)
            base = dict(
                layer=layer,
                fold=fold,
                dimensions=dim,
                balanced_accuracy=balanced_accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro"),
                silhouette=silhouette_score(z, truth),
            )
            for i, source in enumerate(labels):
                a, u = x[y == i], z[truth == i]
                for j, target in enumerate(labels):
                    if i == j:
                        continue
                    b, v = x[y == j], z[truth == j]
                    centered = u - a.mean(0)
                    methods = {
                        "Identity": u,
                        "Arithmetic": centered + b.mean(0),
                        "Gaussian OT": centered @ gaussian_map(a, b, cfg["ridge"])
                        + b.mean(0),
                    }
                    for method, mapped in methods.items():
                        yield dict(
                            base,
                            source=source,
                            target=target,
                            method=method,
                            **conversion(
                                mapped, u, v, probe, j, cfg.get("paired", True)
                            )
                        )
