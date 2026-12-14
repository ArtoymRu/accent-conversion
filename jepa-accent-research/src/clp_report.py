"""Build the CLP-01 paper note and journal entry from verified artifacts."""

import json, re
from pathlib import Path
import pandas as pd

R = Path("results/conditional")
LOG = R.parent / "logs/runs"


def data(name):
    return pd.read_csv(R / (name + ".csv"))


def config(name):
    return json.loads(Path("configs/" + name + ".json").read_text())


def run(name):
    return json.loads((LOG / ("clp01-" + name) / "run.json").read_text())


def peak(name):
    return (
        int(
            re.search(
                r"peak_rss_KiB (\d+)",
                (LOG / ("clp01-" + name) / "stdout.txt").read_text(),
            )[1]
        )
        / 1024
    )


def build():
    cfg = config("clp01")
    g = config("clp01_gate")
    env = json.loads((R / "inputs.json").read_text())
    val, test = run("validation"), run("test")
    check = pd.read_csv(R / "verification.csv.gz")
    assert check.absolute_error.max() < 1e-11
    assert run("verify-retry")["exit_code"] == 0
    gate = data("gate").set_index("encoder").passed.to_dict()
    # This narrative is specific to this pilot. Stop on changed outcomes.
    assert gate == {"jepa": True, "hubert": False}
    names = {"jepa": "Speech-JEPA", "hubert": "HuBERT"}
    audit = data("cache_audit")
    summary = data("summary").set_index(["encoder", "method"])
    effects = data("effects").set_index(["encoder", "against"])
    split = data("splits")
    folds = data("folds").set_index(["encoder", "method", "fold"])
    seeds = data("seeds").query('method=="Content"')
    primary = summary.xs("Content", level=1)
    fit = data("test_fit")
    probe = data("probe_scores").query('phase=="test"').groupby("encoder").hit.mean()
    n = split.outer.nunique()
    cohort = split.speaker.nunique()
    blocks = split[split.role == "test"].block.nunique()
    methods = [
        "Identity",
        "Centroid",
        "Gaussian OT",
        "Entropic OT",
        "Ridge",
        "MLP",
        "Content",
        "PairShuffle",
        "LabelShuffle",
    ]
    table = "| Method | JEPA target | JEPA R@1 | HuBERT target | HuBERT R@1 |\n|---|---:|---:|---:|---:|\n"
    for m in methods:
        label = "**Content**" if m == "Content" else m
        table += (
            "| "
            + label
            + " | "
            + " | ".join(
                f"{summary.loc[e,m][c]:.2%}"
                for e in names
                for c in ("target", "recall")
            )
            + " |\n"
        )
    paired = "| Encoder | Against | Δ target | Δ R@1 ± fold SD | Positive folds | Block A / B | Largest absolute fold target gap |\n|---|---|---:|---:|---:|---:|---:|\n"
    ranges = []
    for e, label in names.items():
        for m in g["comparators"] + ["MLP"]:
            row = effects.loc[e, m]
            diff = (folds.loc[e, "Content"].target - folds.loc[e, m].target).abs().max()
            paired += f"| {label} | {m} | {100*row.delta_target:+.2f} | {100*row.delta_recall:+.2f} ± {100*row.recall_sd:.2f} | {row.positive_folds}/{n} | {100*row.block_a:+.2f} / {100*row.block_b:+.2f} | {100*diff:.2f} |\n"
        s = seeds[seeds.encoder == e].recall
        ranges.append(f"{label} {s.min():.2%}–{s.max():.2%}")
    j = effects.loc["jepa", "Centroid"]
    h = effects.loc["hubert", "Centroid"]
    assert (
        j.delta_recall > 0
        and j.delta_target > 0
        and h.delta_target < 0
        and h.delta_recall < g["min_recall_gain"]
    )
    delta = primary.loc["jepa"] - primary.loc["hubert"]
    assert abs(delta.target) > g["max_target_gap"] and delta.recall < 0
    total = val["elapsed_s"] + test["elapsed_s"]
    top = max(peak("validation"), peak("test"))
    runs = []
    for phase in [
        "prepare",
        "prepare-retry",
        "validation",
        "test",
        "summary",
        "verify",
        "verify-retry",
        "figures",
    ]:
        record = run(phase)
        runs.append(
            dict(
                stage=phase,
                **{
                    key: record[key]
                    for key in (
                        "command",
                        "started",
                        "finished",
                        "elapsed_s",
                        "exit_code",
                        "git_sha",
                    )
                },
                log="../logs/runs/clp01-" + phase + "/",
            )
        )
    pd.DataFrame(runs).to_csv(R / "execution.csv", index=False)
    text = f"""# Conditional latent prediction on L2-ARCTIC

**CLP-01 · Modify and replicate.** On Speech-JEPA the content objective cleared the prespecified pilot gate. Against centroid shift the predictor improved same-text retrieval by {100*j.delta_recall:.2f} percentage points while increasing requested-group predictions by {100*j.delta_target:.2f} points. HuBERT had higher absolute retrieval, but its gain over its own centroid was only {100*h.delta_recall:.2f} points and its target rate fell by {-100*h.delta_target:.2f} points. [Paired effects](effects.csv) · [Decision](gate.csv)

## What was tested

The [earlier matched comparison](../extended/experiment_report.md) remains intact. The [larger five-way run](../pause.md) is paused, with the full comparison **NOT RUN**. We confirmed {audit.verified.sum():,} [feature hashes](cache_audit.csv) across the two complete frozen encoders and reused their utterance means. No new encoder inference. Earlier OT results used a different candidate pool, so we refit those algorithms under the new split.

On [L2-ARCTIC](../../SOURCES.md) we used {cohort} speakers in {split.l1.nunique()} first-language groups and {split.prompt.nunique()} exact common prompts. Each of {n} [outer splits](splits.csv) separates both speakers and texts among training, validation and test. The prompt counts were {cfg['train_prompts']}, {cfg['validation_prompts']} and {blocks} × {cfg['gallery']} respectively. State {cfg['layer']} passes through a {cfg['dimensions']}-dimensional training-only PCA. A [residual MLP](../../research/METHOD.md) with {fit.parameters.iloc[0]:,} [parameters](test_fit.csv) sees a source vector and requested group. It predicts the average of training voices reading the same text in that group. **Content** adds discrimination against other texts in the same group. All neural heads use matched seeds from the [configuration](../../configs/clp01.json).

**Target** is the share of edits classified as the requested L1 by a fixed training probe. **R@1** asks whether the closest of {cfg['gallery']} recordings by the held-out target speaker has the right text. On unmodified test speech [L1 accuracy](probe_scores.csv) was {probe['jepa']:.2%} for Speech-JEPA and {probe['hubert']:.2%} for HuBERT. An edit can exploit this imperfect probe. Retrieval can exploit duration, speaker or recording cues and is insensitive to many word errors.

## Held-out results

{table}
[Means, ranges, MRR and source cosine](summary.csv) · [Selected predictions and ranks](selected_predictions.csv.gz) · [Strength grid](test_curves.csv) · [Figure PDF](tradeoff.pdf)

![Measured target and retrieval trade-offs](tradeoff.png)

Each diamond averages test results at the [fold-specific choices](selection.csv) locked in [the pre-test commit](https://github.com/ArtoymRu/accent-conversion/commit/{test['git_sha']}). Fixed-strength curves are descriptive. The validation target was {cfg['control_reference']:.0%} ± {100*cfg['validation_tolerance']:.0f} points. Content missed the band on {int(primary.loc['jepa','validation_misses'])}/{n} Speech-JEPA folds and {int(primary.loc['hubert','validation_misses'])}/{n} HuBERT folds. We kept the predefined closest-rate fallback. No test retuning.

### Content minus comparator in percentage points

{paired}
[Fold scores](folds.csv) · [By source speaker and block](speakers.csv) · [Blocks](blocks.csv) · [Paired effects](effects.csv) · [Figure PDF](paired.pdf)

![Fold changes in requested L1 and text retrieval](paired.png)

The [gate](../../configs/clp01_gate.json) requires an absolute **mean** target gap ≤{100*g['max_target_gap']:.0f} points and a recall gain ≥{100*g['min_recall_gain']:.0f} points against each of centroid and ridge, positive in ≥{g['min_positive_folds']} folds and both galleries, plus directional shuffle checks. Speech-JEPA passed both comparisons. HuBERT fell short against centroid. Some individual folds had far larger target gaps. Training speakers overlap across folds, so SD describes variation and supplies no independent replication. Across [training seeds](seeds.csv), Content R@1 ranged over {' and '.join(ranges)}.

* Correct pairing improved recall over PairShuffle on both encoders. LabelShuffle weakened target control. The HuBERT pairing comparison and both label controls exceed the rate tolerance. Treat them as diagnostics. See [effect and comparability flags](effects.csv).
* Against the plain MLP, Content increased recall but lowered control on each encoder. Part of that difference could simply reflect a weaker edit. Neither OT variant beat centroid on recall at its selected setting.
* Speech-JEPA Content predicted the requested group {100*delta.target:.2f} points more often than HuBERT Content, with {-100*delta.recall:.2f} points lower recall. These rates are **unmatched** and the probes are different. The relative gain on Speech-JEPA does not demonstrate superior predictive pretraining. Its unedited retrieval was already lower.
* [Source cosine](summary.csv) fell from {summary.loc[('jepa','Identity'),'source_cosine']:.3f} to {primary.loc['jepa','source_cosine']:.3f} on Speech-JEPA and from {summary.loc[('hubert','Identity'),'source_cosine']:.3f} to {primary.loc['hubert','source_cosine']:.3f} on HuBERT. This is a warning about source resemblance. Voice identity, intelligibility, perceptual accent and waveform conversion remain **NOT RUN**.

## Scientific decision

[PACE, LinearVC, AccentFlow and AccentCanvas](../../research/LITERATURE_REVIEW.md) already cover frozen editing, linear prediction, vector shifts and shared prompts. A supervised residual on frozen speech features has weak architectural novelty. The useful question is whether matching the *content* of training pairs improves control beyond an equally supervised linear correction, and whether that survives a change of evaluator. Group averages do not identify the same person's counterfactual accent.

[Next falsification test](../../research/NEXT_STEPS.md) · [Reproduction](../../REPRODUCE.md#clp-01) · [Run ledger](execution.csv)

Validation plus test took {total:.2f} s on CPU with peak process RSS {top:.1f} MiB, excluding preparation and reporting. [Validation log](../logs/runs/clp01-validation/) · [Test log](../logs/runs/clp01-test/) · [Environment and cache fingerprints](inputs.json). The [independent audit](../../src/clp_verify.py) rebuilt validation choices from per-direction records and test rates from individual ranks and predictions. Across {len(check):,} [numeric comparisons](verification.csv.gz), maximum absolute discrepancy was {check.absolute_error.max():.2e}. This checks aggregation and split integrity. It cannot independently establish validity of the representations or probe.
"""
    (R / "REPORT.md").write_text(text)
    marker = "## CLP-01 · Frozen conditional prediction"
    journal = R.parent / "research_journal.md"
    original = journal.read_text().split(marker)[0].rstrip()
    entry = f"""{marker}

{test['started'][:10]} UTC · [Run order, commands, Git revisions and wall times](conditional/execution.csv) · [Scope and sources](../research/LITERATURE_REVIEW.md)

We recovered the [paused branch](pause.md) with no active extraction. The two complete caches made a direct experiment possible. We left the incomplete baseline work paused. The [input audit](conditional/cache_audit.csv) verified {audit.verified.sum():,} files. The [first preparation](logs/runs/clp01-prepare/stderr.txt) stopped when hashing a configuration path. We normalized the path and [repeated the checks](logs/runs/clp01-prepare-retry/). A compact private panel contains only the needed means and audio hashes. An additional workspace copy shares the same storage lifetime.

We changed the question after reading the competing papers. Can correct prompt supervision add something beyond shifting a group mean? We [separated speakers and texts](conditional/splits.csv), fit residuals and shuffled controls, and recorded [validation choices](conditional/selection.csv) in {val['elapsed_s']:.2f} seconds. The [gate and strengths](https://github.com/ArtoymRu/accent-conversion/commit/{test['git_sha']}) were pushed before testing. The [test](logs/runs/clp01-test/) took {test['elapsed_s']:.2f} seconds. The learned weights matched the validation fits.

The [first independent audit](logs/runs/clp01-verify/stderr.txt) asked a direction curve for cosine. Cosine exists only in the selected predictions. We checked the curve's recorded metrics and checked cosine in the selected-point tables. The [retry](logs/runs/clp01-verify-retry/) passed. Neither fix changed any fitted head or operating point.

The [paired comparison](conditional/effects.csv) gave a helpful split decision. Relative to centroid the change in recall was {100*j.delta_recall:+.2f} points for Speech-JEPA and {100*h.delta_recall:+.2f} for HuBERT. HuBERT had the stronger absolute retrieval. Some speaker folds were poorly matched for control. We will test the role of the objective and evaluator before expanding the architecture. [Full report and plots](conditional/REPORT.md) · [Next steps](../research/NEXT_STEPS.md)
"""
    journal.write_text(original + "\n\n" + entry)
    print("Generated report and journal from", len(check), "checks. Stages", len(runs))


if __name__ == "__main__":
    build()
