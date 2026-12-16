"""E4. How many speakers does an accent direction need? (Proposition 1)

A delta is estimated twice, from disjoint sets of S speakers per accent. Half
the squared distance between the two is the error of one estimate; their inner
product is the squared norm of the true delta.

Prediction: error = (2/S) x the speaker variance for the global delta, and
(2/S) x the speaker-x-content variance for the conditional one, with both
variances taken from E1 (plus the small sampling noise of the means). A direction is usable once its error is below its
signal. With four speakers per accent only S = 1, 2 can be measured; a corpus
with more speakers per accent extends the curve.

Journal A9: on the corpus, the two speaker sets of an estimate have the same sex
composition (as the folds of E2 have), and the prediction uses the components of
E1 with each sex's mean profile taken out, the part such sampling does not cancel.

    python -m experiments.e4_speaker_count [--synthetic]
"""
import numpy as np

from experiments.common import accent_pairs, load_table, setup, show, style, write_csv, write_meta
from otaccent import corpus, variance
from otaccent.stats import remove_group_means
from otaccent.synthetic import World

KINDS = {"global": "speaker", "conditional": "speaker x content"}


def main():
    cfg = setup(__doc__)
    if cfg.synthetic:        # more speakers than any cache, to see the whole curve
        tab = World(n_accents=6, speakers_per_accent=32, n_phones=39, dim=64, seed=cfg.seed).table(60)
    else:
        tab = load_table(cfg, cfg.edit_layer)
    strata = None if cfg.synthetic else corpus.sexes(tab.speakers)
    within = tab if strata is None else remove_group_means(tab, strata)
    p, comp, noise = tab.content(), variance.components(within), variance.sampling_noise(within)
    pairs = accent_pairs(cfg, np.unique(tab.accents))
    max_S = min(len(tab.idx(a)) for a in np.unique(tab.accents)) // 2
    rows = []
    for S in [s for s in (1, 2, 4, 8, 16, 32) if s <= max_S]:
        e = [variance.delta_error(tab, a, b, S, p, n_draws=50, seed=cfg.seed, strata=strata) for a, b in pairs]
        for kind, part in KINDS.items():
            rows.append(dict(S=S, delta=kind,
                             error=float(np.mean([x[f"{kind} error"] for x in e])),
                             predicted=2 / S * (comp[part] + noise[part]),
                             signal=float(np.mean([x[f"{kind} signal"] for x in e]))))
    show(rows, ["S", "delta", "error", "predicted", "signal"], "{:.4f}")
    write_csv(cfg.results / "e4_speaker_count.csv", rows)
    write_meta(cfg, "e4_speaker_count")

    plt = style()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for kind in KINDS:
        sel = [r for r in rows if r["delta"] == kind]
        S = np.array([r["S"] for r in sel])
        line, = ax.loglog(S, [r["error"] for r in sel], "o", label=f"{kind}: measured error")
        ax.loglog(S, [r["predicted"] for r in sel], "-", color=line.get_color(), label="(2/S) x variance from E1")
        ax.axhline(np.mean([r["signal"] for r in sel]), ls=":", color=line.get_color(), label="signal")
    ax.set(xlabel="reference speakers per accent, S", ylabel="squared error of the delta", xticks=S,
           xticklabels=S, title="Error of an accent direction")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(cfg.results / "e4_speaker_count.pdf")
    print(f"wrote {cfg.results / 'e4_speaker_count.pdf'}")


if __name__ == "__main__":
    main()
