"""Render the scientific note from checked results and immutable execution records."""

from pathlib import Path
import json, re
import pandas as pd
from .entries import update

R = Path("results")
L = R / "logs/runs"
C = R / "clp02"
T = R / "tlp01"


def run(name):
    return json.loads((L / name / "run.json").read_text())


def commit(name):
    sha = run(name)["git_sha"]
    return f"[{sha[:7]}](https://github.com/ArtoymRu/accent-conversion/commit/{sha})"


def rss(name):
    return (
        int(re.search(r"peak_rss_KiB (\d+)", (L / name / "stdout.txt").read_text())[1])
        / 1024
    )


def table(df, labels, fmt):
    rows = [
        "| " + " | ".join(labels) + " |",
        "|" + "|".join(["---"] * (len(labels) - len(fmt)) + ["---:"] * len(fmt)) + "|",
    ]
    for k, r in df.iterrows():
        k = k if type(k) == tuple else (k,)
        rows.append(
            "| "
            + " | ".join([str(x) for x in k] + [f(x) for f, x in zip(fmt, r)])
            + " |"
        )
    return "\n".join(rows)


def percent(x):
    return f"{x:.2%}"


def delta(x):
    return f"{100*x:+.2f}"


def number(x):
    return f"{x:.3f}"


def load(p):
    return pd.read_csv(p)


def report():
    assert (
        load(C / "verification.csv").error.max() < 1e-11
        and load(T / "verification.csv").error.max() < 1e-10
    )
    s = load(C / "summary.csv").set_index(["encoder", "method"])
    changes = load(C / "effects.csv").set_index(["encoder", "lhs", "rhs"])
    assert not changes.query("rhs=='AffineContent'").gate.astype(str).eq("True").any()
    cols = ["logistic", "nearest", "euclidean", "cosine"]
    short = table(
        changes[cols],
        [
            "Encoder",
            "Left",
            "Right",
            "Δ logistic",
            "Δ nearest",
            "Δ Euclidean",
            "Δ cosine",
        ],
        [delta] * 4,
    )
    counts = load(C / "choice_check.csv")
    probes = load(C / "probe.csv").groupby("encoder")[cols[:2]].mean()
    diag = table(
        probes, ["Original speech", "Logistic L1", "Nearest mean L1"], [percent] * 2
    )
    d = load(T / "summary.csv").set_index(["encoder", "method"])
    gaps = table(
        d,
        [
            "Encoder",
            "Method",
            "Normalized error ↓",
            "Velocity cosine ↑",
            "Variance ratio",
            "Retrieval ↑",
        ],
        [number, number, number, percent],
    )
    gate = json.loads((T / "gate.json").read_text())
    out = ", ".join(k + " " + ("PASS" if v else "FAIL") for k, v in gate.items())
    runlist = [
        "clp02-validation",
        "clp02-test",
        "clp02-check",
        "clp02-choicecheck",
        "tlp01-smoke-jepa",
        "tlp01-smoke-jepa2",
        "tlp01-smoke-direct",
        "tlp01-smoke-hubert",
        "tlp01-extract-jepa",
        "tlp01-extract-hubert",
        "tlp01-score",
        "tlp01-verify",
        "tlp01-figures",
    ]
    timing = sum(run(k)["elapsed_s"] for k in runlist)
    memory = max(
        rss(k)
        for k in [
            "clp02-test",
            "tlp01-extract-jepa",
            "tlp01-extract-hubert",
            "tlp01-score",
        ]
    )
    config = json.load(open("configs/tlp01.json"))
    manifest = load(T / "manifest.csv")
    n = manifest.role.eq("test").sum()
    params = load(T / "fit.csv").groupby("method").parameters.max()
    head = load(T / "checkpoint.csv").query("file=='extras'")
    assert params.Released == head[head.key.str.startswith("decoder.")].parameters.sum()
    text = f"""# From pooled edits to acoustic gap prediction

## CLP-02 · What changed when the losses matched?

[Protocol](../research/CLP02.md) · [Test source and locked choices]({commit('clp02-test').split('](')[1][:-1]}) · [Raw ranks and predictions](clp02/test.csv.gz) · [Summary](clp02/summary.csv) · [Effects](clp02/effects.csv)

The nonlinear advantage failed on both encoders. Under Speech-JEPA the second probe also makes the comparison inconclusive at matched control. Under HuBERT the mean rates match and the nonlinear head delivers essentially the same Euclidean retrieval. This small pilot does not establish statistical equivalence. The strongest positive signal is the effect of correct text pairing and an explicit discrimination loss in an affine model. Relative gains shrink under cosine retrieval. This is a diagnostic on an already inspected cohort.

{diag}

[Original probe scores](clp02/probe.csv). The [audit](clp02/choice_check.csv) recovered all {len(counts)} choices, including {counts.miss.sum()} validation fallbacks. The [test replay](logs/runs/clp02-test/stdout.txt) checked parent decisions and ranks sample by sample. Values below are left minus right in percentage points. The first two columns measure requested group rate and the last two measure prompt retrieval. Comparisons exceeding the [control tolerance](../configs/clp01_gate.json) on either probe are descriptive. Inspect individual [folds](clp02/fold.csv), [text blocks](clp02/block.csv), [seeds](clp02/seed.csv) and [independent counts](clp02/verification.csv).

{short}

![Same edits under two classifiers and two distances](clp02/readouts.png)

## What was released?

The [source and checkpoint audit](../research/JEPA_ARCHITECTURE_AUDIT.md) found a separate EMA transformer and an independently usable {params.Released:,}-parameter [convolutional decoder](tlp01/checkpoint.csv). It predicts masked, time-normalized teacher feedforward representations. The ordinary encoder interface omits this head. We used the hash-pinned author decoder on CPU after two failed functional parity tests. Its [direct reload check](logs/runs/tlp01-smoke-direct/) passed. These are checkpoint observations. We have no evidence that a different pretraining objective caused the differences between encoders.

## TLP-01 · What survives deletion before normalization?

[Contract](../research/TLP01.md) · Extraction source {commit('tlp01-extract-jepa')} · [Dataset and splits](tlp01/manifest.csv) · [Moment and gallery records](tlp01/moments.csv.gz) · [Summary](tlp01/summary.csv)

Each of {len(manifest)} recordings contributed one central acoustic hole. The {n} test examples use different speakers and prompts from the training set. The clean teacher reference and masked context were computed separately. All baselines predict the same hidden interval within each encoder. Only Speech-JEPA supplies a pretrained regression head. The small learned predictor has {params.MLP:,} parameters per encoder [by construction and fit log](tlp01/fit.csv). Compare relative to each encoder's baselines. The teacher and hidden geometries differ.

{gaps}

[Gate](tlp01/gate.json) · {out}. The uniform reference for text retrieval is {1/len(config['test_prompts']):.1%}. Variance is within-gap temporal variation relative to clean targets. Velocity is cosine between flattened first differences. It is set to zero for a constant. [Speaker scores](tlp01/speaker.csv) · [Folds](tlp01/fold.csv) · [Seeds](tlp01/seed.csv) · [Independent checks](tlp01/verification.csv)

![Paired held-out results](tlp01/gaps.png)

## Resource record

[Command and timing ledger](recovery/ledger.csv) · [Environment](recovery/inventory.json) · [JEPA extraction](tlp01/extract_jepa.csv) · [HuBERT extraction](tlp01/extract_hubert.csv)

CLP-02 validation and test took {run('clp02-validation')['elapsed_s']+run('clp02-test')['elapsed_s']:.2f} s combined. The main extraction jobs took {run('tlp01-extract-jepa')['elapsed_s']:.2f} s for JEPA and {run('tlp01-extract-hubert')['elapsed_s']:.2f} s for HuBERT, reusing smoke examples. Gap scoring took {run('tlp01-score')['elapsed_s']:.2f} s. Total logged stage time across CLP-02 and TLP-01 including the failed decoder comparisons, smoke runs, checks and plots was {timing:.2f} s. Peak process RSS among pooled test, extraction and scoring jobs was {memory:.1f} MiB. Downloads, development and narrative generation are excluded. No baseline sweep, foundation training or synthesis ran.

"""
    return text, gate


def main():
    text, gate = report()
    assert gate == {"jepa/Released": True, "jepa/MLP": False, "hubert/MLP": False}
    r = R / "tlp02"
    assert json.load(open(r / "screen_gate.json")) == dict(
        alignment=True, probe=False, proceed=False
    )
    assert load(r / "verification.csv").error.max() < 1e-11
    a = load(r / "screen.csv").set_index("fold")
    labels = load(r / "screen_probe.csv")
    correct = (labels.language == labels.predicted).sum()
    q = load(T / "summary.csv").query("encoder=='jepa'").set_index("method")
    x, y = q.loc["Released"], q.loc["Linear"]
    assert (
        x.hit == y.hit == q.loc["Nearest"].hit
        and x.velocity > y.velocity
        and x.nmse < y.nmse
    )
    s = (
        load(C / "effects.csv")
        .query("lhs=='AffineContent' and rhs=='Affine'")
        .set_index("encoder")
    )
    t = sum(run(k)["elapsed_s"] for k in ("tlp02-screen", "tlp02-verify"))
    text += f"""## TLP-02 · Feasibility screen only

[Protocol](../research/TLP02.md) · Screen source {commit('tlp02-screen')} · [Summary](tlp02/screen.csv) · [Training pairs](tlp02/screen_pairs.csv.gz) · [Probe predictions](tlp02/screen_probe.csv) · [Verification](tlp02/verification.csv)

Using complete training readings, we compared normalized-time trajectories across different speakers and L1 groups. We also cross-fitted an L1 probe on trajectory statistics, excluding the evaluated speakers and texts. No conditional predictor received these examples. The screen and audit took {t:.2f} s combined.

{table(a[['retrieval','matched','wrong','probe']],['Training fold','Text retrieval','Matched velocity','Wrong text velocity','L1 accuracy'],[percent,number,number,percent])}

The matched comparisons reverse the same pairs across folds, explaining identical mean temporal similarities. Even the positive average does not certify local alignment. The probe classified {correct} of {len(labels)} readings correctly ({correct/len(labels):.2%}), exactly uniform guessing for {labels.language.nunique()} groups. The [gate](tlp02/screen_gate.json) required a strictly higher rate. Conditional training, shuffled-condition comparisons and conditional test evaluation are **NOT RUN**. This blocks the chosen readout on this cohort. It cannot show that the features contain no accent information. The screen used a different prediction task and data reduction from CLP-02.

![Training-only feasibility checks](tlp02/screen.png)

## Scientific decision · test the metric before extending the model

**The surprising result is a dissociation.** The released head had first-difference cosine {x.velocity:.3f} versus {y.velocity:.3f} for interpolation. Yet the released head, interpolation and nearest boundary all reached {x.hit:.2%} same-speaker retrieval. The fixed MLP lost almost all within-gap variance. Its failure is specific to this small fit. The pretrained head has access to globally contextualized states and much more training. HuBERT has no matched pretrained regression head. No JEPA-family advantage follows.

The clean reference shares visible speech, position and length with the input. Global context can identify the recording even when the local trajectory is poor. The acoustic intervention and [smoke checks](tlp01/smoke_jepa.csv) guard against direct signal reuse. They do not show that the model recovered particular words. High retrieval in a small gallery is therefore a weak safeguard for translation.

[Pertinent work](../research/LITERATURE_REVIEW.md) already establishes teacher prediction, visible-token encoding, conditional speech prediction and infilling. The defensible paper candidate is a controlled evaluation of what latent speech prediction metrics reward. No claim of architectural novelty, accent conversion, preserved identity or independent replication is warranted.

**Cheapest next falsifier · NOT RUN.** Freeze a temporal-order ablation on stored predictions. Reverse the predicted frames within each gap, preserving the mean and all frame values. Compare paired changes in retrieval and velocity against the same clean references. If retrieval drops alongside velocity, weaken the shortcut explanation. If retrieval stays high, test same-text references from different speakers and context-swapped targets on an untouched corpus. The reversal needs no new audio, training or encoder forward pass. Reserve one CPU minute as a planning limit. See [decision matrix](../DECISIONS.md) and [external validation](../RESEARCH_ROADMAP.md).

[Experiment registry](../EXPERIMENT_REGISTRY.csv) · [Recovery limitations](../research/RECOVERY.md) · [Reproduction](../REPRODUCE.md#clp-02-and-temporal-work)
"""
    (R / "TEMPORAL_REPORT.md").write_text(text)
    update(
        R / "research_journal.md",
        f"""## CLP-02 · Close pooled editing

[Recovery](../research/RECOVERY.md) found the complete private pooled panel and no independent backup evidence. Historical phone centers could not supply the sequences needed for temporal work. We preserved the paused five-way run.

[Validation](logs/runs/clp02-validation/) and [locked test](logs/runs/clp02-test/) reused the parent choices and added loss-matched affine heads. Adding text discrimination to the affine model changed Euclidean R@1 by {100*s.loc['jepa','euclidean']:+.2f} points on Speech-JEPA and {100*s.loc['hubert','euclidean']:+.2f} on HuBERT. The [alternate readouts](clp02/effects.csv) changed apparent comparability. We closed the nonlinear claim after [independent counting](clp02/verification.csv) and [selection replay](clp02/choice_check.csv).
""",
    )
    update(
        R / "research_journal.md",
        f"""## TLP-01 · Test the actual masked predictor

The [architecture audit](../research/JEPA_ARCHITECTURE_AUDIT.md) located the predictor and EMA transformer in separate weights. Two [functional](logs/runs/tlp01-smoke-jepa/) [attempts](logs/runs/tlp01-smoke-jepa2/) failed numerical parity. We loaded the actual upstream decoder and checked exact reloads and hidden-sample substitution. We committed the [raw-gap contract](../research/TLP01.md) before extraction.

The released head passed [both held-out folds](tlp01/fold.csv). Its normalized error was {x.nmse:.3f} versus {y.nmse:.3f} for interpolation, despite matching retrieval. That divergence moved the priority from editing architectures to testing measurement validity. [Checks](tlp01/verification.csv) · [Wall times](recovery/ledger.csv)
""",
    )
    update(
        R / "research_journal.md",
        f"""## TLP-02 · Stop at the training screen

Text matching survived normalized-time binning, but the [cross-fitted L1 probe](tlp02/screen_probe.csv) scored {correct}/{len(labels)}. The [independent recount](tlp02/verification.csv) confirmed the blocked decision. Conditional fits and evaluation are NOT RUN. The same corpus has now informed several research decisions. Require fresh material for confirmation. [Report](TEMPORAL_REPORT.md) · [Decision record](../DECISIONS.md)
""",
    )
    print("Rendered verified report and bounded journal entries.")


if __name__ == "__main__":
    main()
