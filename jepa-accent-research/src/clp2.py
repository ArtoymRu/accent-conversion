"""CLP-02 loss-matched affine heads and two readouts of each edit."""

import sys, json, time, resource
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from . import clp as old
from .clp_prepare import digest, atomic

R = Path("results/clp02")
C = json.loads(Path("configs/clp02.json").read_text())
P = old.CFG


def save(d, name):
    R.mkdir(exist_ok=True)
    atomic(
        R / name,
        lambda p: d.to_csv(
            p,
            index=False,
            compression=(
                {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
            ),
        ),
    )


def fit(train, methods):
    x, t, p, bank, sp = old.training_pairs(train)
    gallery = torch.tensor(bank, dtype=torch.float32)
    for seed in P["seeds"]:
        for m in methods:
            if m == "Centroid":
                continue
            start = time.monotonic()
            torch.manual_seed(seed)
            net = (
                torch.nn.Linear(old.D + 6, old.D)
                if m.startswith("Affine")
                else old.network()
            )
            opt = torch.optim.AdamW(
                net.parameters(), lr=P["learning_rate"], weight_decay=P["weight_decay"]
            )
            inputs, y, _, match = old.supervised(
                x, t, p, sp, "PairShuffle" if "Shuffle" in m else m, seed
            )
            for _ in range(P["epochs"]):
                out = inputs[:, : old.D] + net(inputs)
                loss = (out - gallery[t, y]).square().mean()
                if m not in ("Affine", "MLP"):
                    logits = (
                        2 * out @ gallery.flatten(0, 1).T
                        - gallery.square().sum(2).flatten()
                    )
                    logits = logits.reshape(len(x), 6, -1)[torch.arange(len(t)), t]
                    loss = loss + P[
                        "content_weight"
                    ] * torch.nn.functional.cross_entropy(
                        logits / (2 * old.D * P["temperature"]), y
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
            assert torch.isfinite(loss)
            yield m, seed, net.eval(), dict(
                pair_match=match,
                loss=loss.item(),
                parameters=sum(w.numel() for w in net.parameters()),
                seconds=time.monotonic() - start,
            )


def main(phase):
    assert phase in ["validation", "test"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test = phase == "test"
    info = json.loads((old.OUT / "inputs.json").read_text())
    for k, path in [
        ("panel", old.PANEL),
        ("manifest", old.MAN),
        ("splits", old.OUT / "splits.csv"),
        ("config", C["parent"]),
    ]:
        assert digest(path) == info[k]
    assert (
        digest(old.OUT / "selection.csv")
        == json.load(open(C["gate"]))["selection_sha256"]
    )
    if test:
        assert (
            digest(R / "selection.csv")
            == Path("configs/clp02.lock").read_text().strip()
        )
        sel = pd.read_csv(R / "selection.csv").set_index(old.INDEX)
    panel = np.load(old.PANEL)
    splits = pd.read_csv(old.OUT / "splits.csv")
    rows = []
    fits = []
    probes = []
    for e in P["models"]:
        for f in range(4):
            base = dict(encoder=e, fold=f)
            df = splits[splits.outer == f].reset_index(drop=True)
            assert np.array_equal(df.sha256.values, panel["audio"])
            train, z, d, probe = old.view(df, panel[e], phase)
            means = train.mean((1, 2))
            probes.append(
                d[["block", "speaker", "prompt", "language", "predicted"]].assign(
                    **base, nearest=cdist(z.reshape(-1, old.D), means).argmin(1)
                )
            )
            heads = list(fit(train, C["methods" if test else "validate"]))
            if test:
                heads.append(("Centroid", -1, None, {}))
            for m, s, head, log in heads:
                args = dict(**base, method=m, seed=s)
                if log:
                    fits.append(dict(**args, **log))
                for b, g in enumerate(z):
                    for i, j in np.ndindex(6, 6):
                        if i == j:
                            continue
                        u = g[i]
                        v = g[j]
                        if head is None:
                            r = means[j] - means[i]
                        else:
                            with torch.no_grad():
                                r = head(
                                    torch.tensor(
                                        old.conditioning(u, np.full(len(u), j)),
                                        dtype=torch.float32,
                                    )
                                ).numpy()
                        a = dict(**args, block=b, source=i, destination=j)
                        grid = [sel.loc[(e, f, m), "strength"]] if test else old.GRID
                        for k in grid:
                            pred = u + k * r
                            guess = probe.predict(pred)
                            rank = (
                                lambda metric: np.argsort(
                                    np.argsort(
                                        cdist(pred, v, metric), axis=1, kind="stable"
                                    ),
                                    axis=1,
                                ).diagonal()
                                + 1
                            )
                            eu = rank("euclidean")
                            if test:
                                nc = cdist(pred, means).argmin(1)
                                cos = rank("cosine")
                                for q in range(len(u)):
                                    rows.append(
                                        dict(
                                            **a,
                                            strength=k,
                                            prompt=P["train_prompts"]
                                            + P["validation_prompts"]
                                            + b * len(u)
                                            + q,
                                            predicted=guess[q],
                                            nearest=nc[q],
                                            rank=eu[q],
                                            cosine_rank=cos[q]
                                        )
                                    )
                            else:
                                rows.append(
                                    dict(
                                        **a,
                                        strength=k,
                                        target=(guess == j).mean(),
                                        recall=(eu == 1).mean()
                                    )
                                )
            print(phase, e, f, len(rows), flush=True)
    save(pd.DataFrame(fits), phase + "_fit.csv")
    obs = pd.concat(probes)
    save(obs, phase + "_probe.csv")
    for col in ["predicted", "nearest"]:
        save(
            obs.groupby(["encoder", "fold", "language", col])
            .size()
            .rename("n")
            .reset_index(),
            phase + "_" + col + "_confusion.csv",
        )
    raw = pd.DataFrame(rows)
    if test:
        ref = pd.read_csv(old.OUT / "selected_predictions.csv.gz")
        keys = [
            "encoder",
            "fold",
            "method",
            "seed",
            "block",
            "source",
            "destination",
            "prompt",
        ]

        def old_only(t):
            return (
                t[t.method.isin(set(C["methods"]) - set(C["validate"]))]
                .set_index(keys)
                .sort_index()[["strength", "predicted", "rank"]]
            )

        pd.testing.assert_frame_equal(old_only(raw), old_only(ref), check_exact=True)
        print("CLP-01 decisions and ranks matched", len(old_only(raw)))
        save(raw, "test.csv.gz")
    else:
        save(raw, "validation.csv.gz")
        ref = pd.read_csv(old.OUT / "selection.csv")
        keep = ref[ref.method.isin(C["methods"])]
        save(pd.concat([keep, old.select(raw)]), "selection.csv")
    print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main(sys.argv[1])
