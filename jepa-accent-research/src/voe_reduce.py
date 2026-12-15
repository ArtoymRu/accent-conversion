"""Dyad and prompt clustered intervals with shared draws across all controls."""

import sys, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from .voe_select import C, OUT, save

GROUP = ["mode", "reference", "method"]
CELL = ["pair", "utterance"]
META = ["same_l1", "gender", "text", "agreement"]


def weights(cells):
    rng = np.random.default_rng(C["seed"])
    chunks = []
    remain = C["bootstrap"]
    while remain:
        w = np.ones((remain, len(cells)))
        for key in CELL:
            code, ids = pd.factorize(cells[key])
            w *= rng.multinomial(
                len(ids), np.full(len(ids), 1 / len(ids)), size=remain
            )[:, code]
        w = w[w.sum(1) > 0]
        chunks.append(w / w.sum(1, keepdims=True))
        remain -= len(w)
    return np.concatenate(chunks)


def summarize(d):
    # Keep prompt index distinct from the text-mismatch condition.
    t = d.pivot_table(
        index=GROUP + CELL + META + ["side", "target"],
        columns="condition",
        values="score",
    ).reset_index()
    assert not t[["speaker", "matched", "other_text", "both"]].isna().any().any()
    t["delta"] = t.speaker - t.matched
    t["win"] = (t.delta > 0) + 0.5 * (t.delta == 0)
    t["text_delta"] = t.other_text - t.matched
    t["joint_delta"] = t.both - t.matched
    t["cross_text_speaker"] = t.both - t.other_text
    metrics = [
        "matched",
        "speaker",
        "delta",
        "win",
        "other_text",
        "both",
        "text_delta",
        "joint_delta",
        "cross_text_speaker",
    ]
    cells = t.groupby(GROUP + CELL + META, as_index=False)[metrics].mean()
    cells["symmetric_win"] = (cells.delta > 0) + 0.5 * (cells.delta == 0)
    metrics += ["symmetric_win"]
    assert len(t) == 2 * len(cells)
    base = cells[CELL].drop_duplicates().sort_values(CELL)
    w = weights(base)
    output = []
    samples = {}
    for key, g in cells.groupby(GROUP):
        g = g.sort_values(CELL)
        assert np.array_equal(g[CELL].values, base.values)
        a = g[metrics].values
        draws = w @ a
        samples[key] = draws[:, metrics.index("win")]
        means = g.groupby("pair").delta.mean().values
        signs = np.array(list(itertools.product([-1, 1], repeat=len(means))))
        p = np.mean((signs @ means) >= means.sum() - 1e-12)
        u = t.set_index(GROUP).sort_index().loc[key]
        auc = roc_auc_score(np.repeat([0, 1], len(u)), np.r_[u.matched, u.speaker])
        row = dict(
            zip(GROUP, key),
            auc=auc,
            positive_dyads=int((means > 0).sum()),
            p_flip=p,
            n=len(g),
        )
        for i, k in enumerate(metrics):
            row[k] = a[:, i].mean()
            row[k + "_lo"], row[k + "_hi"] = np.quantile(draws[:, i], [0.025, 0.975])
        output.append(row)
    return t, cells, pd.DataFrame(output), samples


def decide(summary, samples, stage):
    a = summary.query("mode=='primary' and reference=='clean'").set_index("method")
    head = a.loc["head"]
    best = a.drop("head").win.idxmax()
    advantage = head.win - a.loc[best].win
    boot = samples["primary", "clean", "head"] - np.max(
        [samples["primary", "clean", m] for m in a.index if m != "head"], axis=0
    )
    lower, upper = np.quantile(boot, [0.025, 0.975])
    g = summary.query("mode=='guard' and reference=='clean' and method=='head'").iloc[0]
    z = summary.query(
        "mode=='primary' and reference=='isolated' and method=='head'"
    ).iloc[0]
    gates = dict(
        size=head.delta >= C["min_delta"],
        accuracy=head.win >= C["min_accuracy"],
        quality=head.matched < C["max_matched"],
        consistency=head.positive_dyads >= (3 if stage == "pilot" else 6),
        boundary=g.delta >= C["min_guard_delta"] and g.win >= 0.60,
        reference=z.delta > 0 and z.win >= 0.60,
        advantage=advantage >= C["min_advantage"],
    )
    if stage == "held":
        gates.update(inference=head.delta_lo > 0 and lower > 0 and head.p_flip <= 0.05)
    return dict(
        **gates,
        passed=all(gates.values()),
        best=best,
        difference=advantage,
        difference_lo=lower,
        difference_hi=upper
    )


def main(stage):
    d = pd.read_csv(OUT / stage / "scores.csv").replace(
        {"condition": {"text": "other_text"}}
    )
    t, c, s, draws = summarize(d)
    for table, name in [(t, "directions"), (c, "paired"), (s, "summary")]:
        save(table, stage + "/" + name)
    print(
        s.query("reference=='clean' and mode=='primary' or method=='head'")[
            GROUP
            + [
                "matched",
                "speaker",
                "delta",
                "delta_lo",
                "delta_hi",
                "win",
                "win_lo",
                "win_hi",
                "auc",
                "positive_dyads",
                "p_flip",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    gate = decide(s, draws, stage)
    save([gate], stage + "/gate")
    print(gate)


if __name__ == "__main__":
    main(sys.argv[1])
