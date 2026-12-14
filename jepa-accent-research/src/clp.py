"""CLP-01. Fit only on train rows. Validation never projects the test intersection."""

import json, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from .clp_prepare import CFG, OUT, MAN, PANEL, ROOT, digest, atomic
from .mappings import maps

D = CFG["dimensions"]
N = 6
GRID = np.array(CFG["strengths"])
HEADS = ["MLP", "Content", "PairShuffle", "LabelShuffle"]
INDEX = ["encoder", "fold", "method"]


def csv(df, name):
    if not np.isfinite(df.select_dtypes("number")).all().all():
        raise ValueError(name)
    atomic(
        OUT / name,
        lambda p: df.to_csv(
            p,
            index=False,
            compression=(
                {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
            ),
        ),
    )


def training_pairs(x):
    # group, speaker, training prompt, channel
    l, s, p, d = x.shape
    a, b, c, t = np.indices((l, s, p, l))
    i, j, h, k = [u[a != t] for u in (a, b, c, t)]
    return x[i, j, h], k, h, x.mean(1), i * s + j


def conditioning(x, target):
    return np.concatenate([x, np.eye(N)[target]], axis=1)


def network():
    return nn.Sequential(
        nn.Linear(D + N, CFG["width"]), nn.GELU(), nn.Linear(CFG["width"], D)
    )


def supervised(x, labels, prompts, speakers, method, seed):
    rng = np.random.default_rng(seed)
    y = prompts.copy()
    if method == "PairShuffle":
        for i in np.unique(speakers):
            for j in range(N):
                ix = np.flatnonzero((speakers == i) & (labels == j))
                if len(ix) == 0:
                    continue
                perm = rng.permutation(ix)
                while (perm == ix).any():
                    perm = rng.permutation(ix)
                y[ix] = prompts[perm]
        assert (y != prompts).all()
    condition = rng.permutation(labels) if method == "LabelShuffle" else labels
    return (
        torch.tensor(conditioning(x, condition), dtype=torch.float32),
        torch.tensor(y),
        float((condition == labels).mean()),
        float((y == prompts).mean()),
    )


def fit(train):
    x, t, p, bank, sp = training_pairs(train)
    ridge = Ridge(alpha=CFG["ridge_alpha"]).fit(conditioning(x, t), bank[t, p] - x)
    states = {}
    logs = []
    gallery = torch.tensor(bank, dtype=torch.float32)
    for seed in CFG["seeds"]:
        for method in HEADS:
            begin = time.monotonic()
            torch.manual_seed(seed)
            net = network()
            optim = torch.optim.AdamW(
                net.parameters(),
                lr=CFG["learning_rate"],
                weight_decay=CFG["weight_decay"],
            )
            feat, truth, label_match, pair_match = supervised(x, t, p, sp, method, seed)
            targets = gallery[t, truth]
            for epoch in range(CFG["epochs"]):
                pred = feat[:, :D] + net(feat)
                loss = (pred - targets).square().mean()
                if method != "MLP":
                    # Drop the prediction norm, constant over candidate prompts.
                    logits = (
                        2 * pred @ gallery.flatten(0, 1).T
                        - gallery.square().sum(2).flatten()
                    )
                    logits = logits.reshape(len(t), N, -1)[torch.arange(len(t)), t]
                    loss = loss + CFG["content_weight"] * nn.functional.cross_entropy(
                        logits / (2 * D * CFG["temperature"]), truth
                    )
                optim.zero_grad()
                loss.backward()
                optim.step()
            if not torch.isfinite(loss):
                raise ValueError(method)
            states[method, seed] = net.state_dict()
            logs.append(
                dict(
                    method=method,
                    seed=seed,
                    parameters=sum(w.numel() for w in net.parameters()),
                    label_match=label_match,
                    pair_match=pair_match,
                    final_loss=loss.item(),
                    elapsed_s=time.monotonic() - begin,
                )
            )
    return ridge, states, logs


def view(df, X, phase):
    # Projection is fitted only on the selected training intersection.
    tr = df.role.eq("train")
    fit = df[tr].sort_values(["language", "speaker", "prompt"])
    selected = df[df.role == phase].sort_values(["block", "language", "prompt"])
    assert set(fit.prompt).isdisjoint(selected.prompt) and set(fit.speaker).isdisjoint(
        selected.speaker
    )
    pca = PCA(D, svd_solver="full").fit(X[fit.index].astype(float))

    def transform(rows):
        return pca.transform(X[rows.index].astype(float)) / np.sqrt(
            pca.explained_variance_.mean()
        )

    train = transform(fit)
    z = transform(selected)
    probe = LogisticRegression(C=CFG["probe_C"], max_iter=2000).fit(train, fit.language)
    selected = selected.assign(predicted=probe.predict(z))
    return (
        train.reshape(N, 2, -1, D),
        z.reshape(-1, N, CFG["gallery"], D),
        selected,
        probe,
    )


def methods(train, i, j, u, ridge, states):
    a, b = [train[g].reshape(-1, D) for g in (i, j)]
    baselines, _, _, _ = maps(a, b, u)
    for name, out in baselines.items():
        yield name, -1, out
    features = conditioning(u, np.full(len(u), j))
    yield "Ridge", -1, u + ridge.predict(features)
    net = network().eval()
    with torch.inference_mode():
        for (name, seed), state in states.items():
            net.load_state_dict(state)
            yield name, seed, u + net(
                torch.tensor(features, dtype=torch.float32)
            ).numpy()


def select(curves):
    group = curves.groupby(INDEX + ["strength"], as_index=False)[
        ["target", "recall"]
    ].mean()
    group["gap"] = (group.target - CFG["control_reference"]).abs()
    group["miss"] = group.gap > CFG["validation_tolerance"] + 1e-12
    group["penalty"] = np.where(group.miss, group.gap, 0.0)
    group = group.sort_values(
        ["miss", "penalty", "recall", "gap", "strength"],
        ascending=[True, True, False, True, True],
    )
    return group.drop_duplicates(INDEX).drop(columns="penalty").sort_values(INDEX)


def evaluate(base, train, Z, df, probe, ridge, states, choices):
    curve = []
    raw = []
    for block, g in enumerate(Z):
        for i, j in np.ndindex(N, N):
            if i == j:
                continue
            u, v = g[i], g[j]
            rows = df[(df.block == block) & (df.language == i)]
            target = df[(df.block == block) & (df.language == j)]
            assert np.array_equal(rows.prompt.values, target.prompt.values)
            assert rows.speaker.nunique() == target.speaker.nunique() == 1
            names = dict(
                **base,
                block=block,
                source=i,
                destination=j,
                speaker=rows.speaker.iloc[0],
                reference=target.speaker.iloc[0],
            )
            for method, seed, y in methods(train, i, j, u, ridge, states):
                grid = GRID[:1] if method == "Identity" else GRID
                pred = u + grid[:, None, None] * (y - u)
                flat = pred.reshape(-1, D)
                guess = probe.predict(flat).reshape(len(grid), -1)
                d = cdist(flat, v).reshape(len(grid), len(u), len(v))
                rank = (
                    np.argsort(np.argsort(d, axis=2, kind="stable"), axis=2).diagonal(
                        axis1=1, axis2=2
                    )
                    + 1
                )
                for r, strength in enumerate(grid):
                    entry = dict(**names, method=method, seed=seed, strength=strength)
                    curve.append(
                        dict(
                            **entry,
                            target=(guess[r] == j).mean(),
                            recall=(rank[r] == 1).mean(),
                            mrr=(1 / rank[r]).mean(),
                        )
                    )
                    if choices is not None and strength == choices[method]:
                        ref = Z[1 - block, i].mean(0)
                        cos = (
                            pred[r]
                            @ ref
                            / (np.linalg.norm(pred[r], axis=1) * np.linalg.norm(ref))
                        )
                        raw.extend(
                            dict(
                                **entry, prompt=p, predicted=l, rank=k, source_cosine=c
                            )
                            for p, l, k, c in zip(rows.prompt, guess[r], rank[r], cos)
                        )
    return curve, raw


def main(phase):
    if phase not in ("validation", "test"):
        raise ValueError(phase)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = json.loads((OUT / "inputs.json").read_text())
    for key, file in [
        ("panel", PANEL),
        ("manifest", MAN),
        ("splits", OUT / "splits.csv"),
        ("config", "configs/clp01.json"),
    ]:
        assert digest(file) == meta[key]
    choice = None
    if phase == "test":
        gate = json.loads(Path("configs/clp01_gate.json").read_text())
        assert digest(OUT / "selection.csv") == gate["selection_sha256"]
        choice = pd.read_csv(OUT / "selection.csv")
    all_splits = pd.read_csv(OUT / "splits.csv")
    curves = []
    samples = []
    probes = []
    fits = []
    panel = np.load(PANEL)
    for model in CFG["models"]:
        X = panel[model]
        for fold in range(4):
            started = time.monotonic()
            base = dict(encoder=model, fold=fold)
            df = all_splits[all_splits.outer == fold].reset_index(drop=True)
            assert np.array_equal(df.sha256.to_numpy(), panel["audio"])
            train, Z, rows, probe = view(df, X, phase)
            probes.append(
                rows[["block", "speaker", "language", "prompt", "predicted"]].assign(
                    **base
                )
            )
            # Each phase deterministically refits, checking that the weights agree.
            ridge, states, logs = fit(train)
            import hashlib

            fingerprint = hashlib.sha256(
                ridge.coef_.tobytes() + ridge.intercept_.tobytes()
            )
            for state in states.values():
                for weight in state.values():
                    fingerprint.update(weight.numpy().tobytes())
            for log in logs:
                fits.append(dict(**base, **log, weights=fingerprint.hexdigest()))
            choices = None
            if phase == "test":
                saved = pd.read_csv(OUT / "validation_fit.csv")
                assert set(
                    saved[(saved.encoder == model) & (saved.fold == fold)].weights
                ) == {fingerprint.hexdigest()}
                choices = (
                    choice[(choice.encoder == model) & (choice.fold == fold)]
                    .set_index("method")
                    .strength.to_dict()
                )
            c, r = evaluate(base, train, Z, rows, probe, ridge, states, choices)
            curves.extend(c)
            samples.extend(r)
            csv(pd.DataFrame(c), f"{phase}_{model}_{fold}.csv.gz")
            print(
                phase,
                model,
                fold,
                "rows",
                len(c),
                "seconds",
                round(time.monotonic() - started, 3),
                flush=True,
            )
    csv(pd.concat(probes), phase + "_probe.csv")
    csv(pd.DataFrame(fits), phase + "_fit.csv")
    if phase == "validation":
        csv(select(pd.DataFrame(curves)), "selection.csv")
    else:
        csv(pd.DataFrame(samples), "selected_predictions.csv.gz")
    print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main(sys.argv[1])
