"""Score missing acoustic spans. Clean targets never enter predictor inputs."""

import json, resource, time
from pathlib import Path
import torch
from torch import nn
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .temporal import R, C, CACHE, panel, digest, atomic


def read(key):
    manifest = panel()
    assert digest(R / "manifest.csv") == Path("configs/tlp01.lock").read_text().strip()
    log = pd.read_csv(R / f"extract_{key}.csv")
    assert log.sha256.tolist() == manifest.sha256.tolist()
    for x in log.itertuples():
        p = CACHE / key / (x.sha256 + ".npz")
        assert digest(p) == x.cache and x.end - x.start == C["length"]
        with np.load(p) as z:
            yield x, {k: z[k] for k in z.files}


def mlp(train, y, test, seed):
    torch.manual_seed(seed)
    length = y.shape[1]

    def inputs(x):
        return torch.cat(
            [
                torch.from_numpy(x.reshape(len(x), -1)).repeat_interleave(length, 0),
                torch.linspace(-1, 1, length).repeat(len(x))[:, None],
            ],
            1,
        )

    a = inputs(train)
    t = torch.from_numpy(y.reshape(-1, y.shape[-1]))
    net = nn.Sequential(
        nn.Linear(a.shape[1], C["width"]), nn.GELU(), nn.Linear(C["width"], y.shape[-1])
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=C["lr"])
    for _ in range(C["epochs"]):
        loss = nn.functional.mse_loss(net(a), t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        pred = net(inputs(test)).reshape(len(test), length, -1).numpy()
    return pred, sum(p.numel() for p in net.parameters()), loss.item()


def score(h, t, labels):
    # Keep inner products for independent reductions without private embeddings.
    dy = np.diff(t, axis=1)
    dh = np.diff(h, axis=1)
    distance = cdist(h.reshape(len(h), -1), t.reshape(len(t), -1), "sqeuclidean")
    for i, x in enumerate(labels.itertuples()):
        gallery = np.flatnonzero(labels.speaker.to_numpy() == x.speaker)
        rank = (
            np.flatnonzero(
                gallery[np.argsort(distance[i, gallery], kind="stable")] == i
            )[0]
            + 1
        )
        v = dict(
            sha256=x.sha256,
            speaker=x.speaker,
            fold=x.fold,
            prompt=x.prompt,
            rank=rank,
            gallery=len(gallery),
        )
        for name, p, q in [
            ("level", h[i], t[i]),
            ("diff", dh[i], dy[i]),
            ("center", h[i] - h[i].mean(0), t[i] - t[i].mean(0)),
        ]:
            for k, a in [("pred", p * p), ("ref", q * q), ("dot", p * q)]:
                v[name + "_" + k] = a.sum()
        v.update(
            sse=((h[i] - t[i]) ** 2).sum(),
            candidates=json.dumps(distance[i, gallery].tolist()),
            correct=int(np.flatnonzero(gallery == i)[0]),
        )
        yield v


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = panel()
    train = d.role.eq("train").to_numpy()
    labels = d[~train].reset_index(drop=True)
    rows = []
    fits = []
    for e in ("jepa", "hubert"):
        cases = list(read(e))
        z = np.stack([x["context"] for _, x in cases])
        y = np.stack([x["target"][r.start : r.end] for r, x in cases])
        t = y[~train].astype(float)
        u = z[~train]
        length = C["length"]
        print(e, len(labels), "cases", flush=True)

        def record(method, pred, start, parameters=0, seed=-1, loss="NA"):
            assert pred.shape == t.shape and np.isfinite(pred).all()
            info = dict(encoder=e, method=method, seed=seed)
            fits.append(
                dict(
                    **info,
                    parameters=parameters,
                    seconds=time.perf_counter() - start,
                    final_loss=loss,
                )
            )
            rows.extend(dict(**info, **r) for r in score(pred.astype(float), t, labels))

        start = time.perf_counter()
        record("Mean", np.broadcast_to(y[train].mean((0, 1)), t.shape), start)
        start = time.perf_counter()
        k = C["neighbors"]
        left, right = u[:, k - 1 : k], u[:, k : k + 1]
        alpha = (np.arange(length)[None, :, None] + 2) / (length + 3)
        record("Nearest", np.where(alpha < 0.5, left, right), start)
        start = time.perf_counter()
        record("Linear", (1 - alpha) * left + alpha * right, start)
        if e == "jepa":
            start = time.perf_counter()
            weights = pd.read_csv(R / "checkpoint.csv")
            record(
                "Released",
                np.stack([x["pretrained"] for _, x in cases])[~train],
                start,
                int(weights[weights.key.str.startswith("decoder.")].parameters.sum()),
            )
        for seed in C["seeds"]:
            start = time.perf_counter()
            pred, n, loss = mlp(z[train], y[train], u, seed)
            record("MLP", pred, start, n, seed, loss)
    raw = pd.DataFrame(rows)
    atomic(
        R / "moments.csv.gz",
        lambda p: raw.to_csv(p, index=False, compression=dict(method="gzip", mtime=0)),
    )
    pd.DataFrame(fits).to_csv(R / "fit.csv", index=False)
    raw["nmse"] = raw.sse / raw.level_ref
    raw["velocity"] = raw["diff_dot"] / np.sqrt(raw.diff_pred * raw.diff_ref).replace(
        0, np.inf
    )
    raw["variance"] = raw.center_pred / raw.center_ref
    raw["hit"] = raw["rank"] == 1
    metrics = ["nmse", "velocity", "variance", "hit"]
    assert np.isfinite(raw[metrics]).all().all()
    for level in ["fold", "speaker", "seed", "prompt", None]:
        out = raw.groupby(["encoder", "method"] + ([level] if level else []))[
            metrics
        ].mean()
        if level == "fold":
            out["pass_fold"] = (
                (out.nmse < C["max_nmse"])
                & (out.velocity > C["min_velocity"])
                & (out.variance > 0)
                & (out.hit > 1 / len(C["test_prompts"]))
            )
        out.to_csv(R / ((level or "summary") + ".csv"))
    print(out.round(4))
    print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    run()
