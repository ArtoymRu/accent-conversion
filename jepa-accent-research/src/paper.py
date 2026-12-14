"""Render only measured values after the independent verification pass."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json
from .real import OUT, LOG, CFG, MODELS, panel
from .verify_real import check

NAMES = dict(
    jepa="Speech-JEPA", hubert="HuBERT", wavlm="WavLM", data2vec="data2vec", mfcc="MFCC"
)
NEURAL = list(NAMES)[:-1]
OT = ["Gaussian OT", "Entropic OT"]


def fmt(v):
    return f"{v:.1%}"


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [header, ["---"] * len(header), *rows]
    )


def write(stage):
    check(stage)
    d = OUT / stage
    scale = stage == "scale"
    dest = OUT if scale else d
    src = "scale/" if scale else ""
    root = "" if scale else "../"
    frame = panel(stage)
    n = frame.l1.nunique()
    p = frame.prompt.nunique()
    speakers = frame.speaker.nunique()
    layers = pd.read_csv(d / "layerwise_metrics.csv")
    mid = pd.read_csv(d / "model_comparison.csv").set_index("model")
    if scale:
        for name in [
            "layerwise_metrics.csv",
            "model_comparison.csv",
            "transport_comparison.csv",
        ]:
            assert (OUT / name).read_bytes() == (d / name).read_bytes()
    effects = pd.read_csv(d / "paired_effects.csv")
    pairs = pd.read_csv(d / "transport_comparison.csv")
    trial = pd.read_csv(d / "matched_speaker_trials.csv")
    ver = pd.read_csv(d / "verification.csv.gz")
    assert (ver.absolute_error < 1e-7).all()

    def state(k):
        return 0 if k == "mfcc" else 6

    def leader(col, maximize=True):
        v = mid.loc[NEURAL, col]
        key = v.idxmax() if maximize else v.idxmin()
        return f"{NAMES[key]} ({fmt(v[key])})"

    performance = []
    depth = []
    geo = []
    transforms = []
    deltas = []
    primary = pairs[
        (pairs.layer.eq(6) | pairs.model.eq("mfcc"))
        & (pairs.strength.eq(1) | pairs.method.eq("Identity"))
    ].set_index(["model", "method"])
    for k, name in NAMES.items():
        row = mid.loc[k]
        performance.append(
            [
                name,
                fmt(row.balanced_accuracy),
                f"{fmt(row.balanced_accuracy_min)}–{fmt(row.balanced_accuracy_max)}",
                fmt(row.macro_f1),
                fmt(row.unseen_accuracy),
                fmt(row.phone_accuracy),
                fmt(row.cross_r1),
                f"{row.cross_mrr:.3f}",
                fmt(row.eer),
            ]
        )
        s = layers[layers.model == k]

        def best(col):
            b = s.loc[s[col].idxmax()]
            return f"{int(b.layer)} ({fmt(b[col])})"

        if k in NEURAL:
            depth.append(
                [
                    name,
                    best("balanced_accuracy"),
                    best("unseen_accuracy"),
                    best("phone_accuracy"),
                    best("cross_r1"),
                ]
            )
        w = pd.read_csv(d / f"{k}_wasserstein.csv")
        same = trial[(trial.model == k) & (trial.layer == state(k))]
        geo.append(
            [
                name,
                f"{row.effective_rank:.2f}",
                f"{row.twonn:.2f}",
                f"{row.within_speaker:.2f}",
                f"{row.within_l1:.2f}",
                f"{row.between_l1:.2f}",
                f"{row.l1_silhouette:.3f}",
                f"{row.speaker_silhouette:.3f}",
                f"{w[w.layer==state(k)].w2_reg.mean():.2f}",
                fmt(same.eer.mean()),
            ]
        )
        for method in ["Identity", "Centroid", *OT]:
            r = primary.loc[(k, method)]
            transforms.append(
                [
                    name,
                    method,
                    fmt(r.target_rate),
                    f"{r.energy:.3f}",
                    f"{r.mmd2:.3f}",
                    fmt(r.retrieval),
                    f"{r.paired_rmse:.3f}",
                    f"{r.displacement:.3f}",
                    f"{r.source_cosine:.3f}",
                ]
            )
            if method in OT:
                g = effects[
                    (effects.model == k)
                    & (effects.method == method)
                    & (effects.layer == state(k))
                ].set_index("metric")
                deltas.append(
                    [name, method]
                    + [
                        f"{g.loc[c,'mean']*factor:+.2f} ± {g.loc[c,'std']*factor:.2f}"
                        for c, factor in [
                            ("energy", 1),
                            ("target_rate", 100),
                            ("retrieval", 100),
                        ]
                    ]
                )
    controlling = mid.loc[NEURAL, "balanced_accuracy"].idxmax()
    j = mid.loc["jepa"]
    jc = primary.loc["jepa", "Centroid"]
    je = primary.loc["jepa", "Entropic OT"]
    jg = primary.loc["jepa", "Gaussian OT"]
    joint = (
        effects[effects.model != "mfcc"]
        .pivot(index=["model", "layer", "method"], columns="metric", values="mean")
        .reset_index()
    )
    joint["joint_gain"] = (
        (joint.energy < 0) & (joint.target_rate >= 0) & (joint.retrieval >= 0)
    )
    joint.to_csv(d / "joint_effects.csv", index=False)
    comparison = []
    for method in OT:
        r = joint[joint.method == method]
        wins = r[r.joint_gain]
        loc = (
            ", ".join(f"{NAMES[x.model]} {x.layer}" for x in wins.itertuples())
            or "None"
        )
        comparison.append(
            [
                method,
                len(r),
                sum(r.energy < 0),
                sum(r.target_rate > 0),
                sum(r.retrieval > 0),
                len(wins),
                loc,
            ]
        )
    # The strict joint criterion was added for descriptive interpretation.
    results = table(
        [
            "Encoder",
            "L1 BA",
            "Fold range",
            "Macro F1",
            "Unseen BA",
            "Phone accuracy",
            "Cross-L1 R@1",
            "MRR",
            "EER ↓",
        ],
        performance,
    )
    depth_table = table(
        ["Encoder", "L1 BA", "Unseen BA", "Phone accuracy", "R@1"], depth
    )
    distances = table(
        [
            "Encoder",
            "Rank",
            "TwoNN",
            "Within speaker",
            "Within L1",
            "Across L1",
            "Sil. L1",
            "Sil. speaker",
            "W₂",
            "Matched EER ↓",
        ],
        geo,
    )
    method_table = table(
        [
            "Encoder",
            "Transform",
            "Target",
            "Energy ↓",
            "MMD² ↓",
            "R@1",
            "Paired RMSE",
            "Move",
            "Source cos.",
        ],
        transforms,
    )
    delta_table = table(
        ["Encoder", "Relative to shift", "Δ energy", "Δ target (pp)", "Δ R@1 (pp)"],
        deltas,
    )
    joint_table = table(
        [
            "Method",
            "Model-states",
            "Lower energy",
            "Higher target",
            "Higher recall",
            "Joint",
            "Joint locations",
        ],
        comparison,
    )
    higher = [
        title
        for col, title in [
            ("balanced_accuracy", "L1 accuracy"),
            ("unseen_accuracy", "unseen L1 accuracy"),
            ("phone_accuracy", "phone accuracy"),
            ("cross_r1", "prompt recall"),
            ("cross_mrr", "MRR"),
        ]
        if mid.loc[NEURAL, col].idxmax() == "jepa"
    ]
    if mid.loc[NEURAL, "eer"].idxmin() == "jepa":
        higher.append("lowest EER")
    win = ", ".join(higher) if higher else "none of the listed probe metrics"
    cfg = CFG["stages"]["scale"]
    limits = f"""# Scope and limitations

- The requested {cfg[1]}-prompt panel is **NOT RUN**. [The transcript audit]({root}logs/transcript_audit.csv) records which IDs are shared by all speakers and which have more than one text. The manual derivative supports {panel('scale').prompt.nunique()} exact matches. We did not silently substitute unaligned speech.
- The L1 labels are proxies. One speaker per L1 is held out in each fold. Accent, individual identity, recording channel and reading style may covary. Folds overlap in training speakers. Do not treat utterances or ordered group pairs as independent subjects.
- The default test uses familiar prompts. The separate unseen-text probe refits the entire pipeline. Unseen-text transport and out-of-corpus transfer are **NOT RUN**.
- Phone results are limited to the {CFG['phone_prompts']}-prompt annotated panel, also when reported beside larger utterance experiments. Phone supervision uses normalized perceived labels and a nearest frame center. MFCC and neural frame dimensions differ.
- UMAP and PCA show training speakers from one fold. Intrinsic dimensions are descriptive estimates in a truncated coordinate system. W₂ assumes regularized Gaussian moments. Hyperparameter tuning and multiple-seed sensitivity tests are **NOT RUN**.
- Content-conditioned transport, waveform synthesis, ASR intelligibility, listening tests and perceptual voice preservation are **NOT RUN**. Source cosine measures similarity to an enrollment vector and can reflect L1. The accent probe supplies a model-specific score that a transformation can exploit.
- The code and model card verify Speech-JEPA's architecture and training objective. A separate paper establishing provenance for these specific weights is unconfirmed. This comparison cannot isolate the training objective from data, architecture or preprocessing.
- Earlier exploratory processes recorded combined stdout and stderr. [Provenance notes]({root}logs/original/README.md) document missing timestamps and dirty working trees. The controlled replay reuses those feature caches. The independent audit recomputes summary metrics, not a second training or a replication with new speakers.
"""
    (dest / "limitations.md").write_text(limits)
    sentence = (
        "The sign of the retrieval trade-off depends on the model and state."
        if (joint.retrieval > 0).any() and (joint.retrieval < 0).any()
        else "See the state-by-state paired effects for the direction of change."
    )
    main = f"""# Does Speech-JEPA improve latent accent transfer?

## 1. Abstract

We compared four frozen speech encoders and MFCC on [the matched L2-ARCTIC panel]({src}splits.csv), with {len(frame):,} recordings from {speakers} speakers. At the fixed middle state, the strongest neural L1 balanced accuracy was {leader('balanced_accuracy')}, while cross-L1 sentence retrieval was highest for {leader('cross_r1')}. For Speech-JEPA the [centroid and entropic maps](transport_comparison.csv) respectively yielded {fmt(jc.target_rate)} and {fmt(je.target_rate)} target predictions and {fmt(jc.retrieval)} and {fmt(je.retrieval)} prompt recall. These are representation-level outcomes. They do not establish audible conversion.

## 2. Research questions

Does Speech-JEPA differ in geometry (H1), offer a better control–content compromise (H2), or benefit more from transport than a linear shift (H3)? We examine how this depends on depth (H4) and whether the probes can identify an objective-specific information distribution (H5).

## 3. Related work

[Original sources and licenses]({root}../SOURCES.md) document HuBERT's masked unit prediction, WavLM's speech pretraining and data2vec's contextual target prediction. Speech-JEPA predicts masked latent targets from an EMA speech teacher. We use its released encoder. Gaussian optimal transport moves both mean and covariance. Entropic transport instead smooths a sample coupling and extends its barycentric projection to unseen points.

## 4. Methodology

We use reported first language (L1) as a proxy for accent. The [manifest]({root}dataset_manifest.csv) identifies identical inputs, local annotation paths and hashes. We average individual encoder states in time, then fit {CFG['dimensions']}-dimensional PCA and a common within-space scalar normalization using training speakers only. Logistic regression measures L1. A separate ridge classifier reads aligned phone frames. Verification enrolls speakers with other prompts and compares cosine scores. Retrieval searches a different L1 speaker's gallery of {p} prompts. The source and requested target labels select an ordered mapping. All transformations train exclusively on training speakers.

The [exact protocol]({root}../REPRODUCE.md) specifies the covariance ridge, training-derived entropic scale, distances, fold-specific preprocessing and interpolation strengths. Every strength was evaluated directly. We report mean directed-pair outcomes within each fold, then weight speaker folds equally. Ranges and paired fold standard deviations are descriptive. No independence of utterances is assumed.

## 5. Experimental setup

[Configuration]({root}../configs/real.json) · [Model revisions]({root}../configs/models.json) · [Host]({root}environment.json) · [Commands and times]({root}logs/execution.csv) · [Raw logs]({root}logs/runs/) · [Forward benchmark]({root}runtime_benchmark.csv)

There are {n} L1 groups and {frame.fold.nunique()} held-out speaker folds. Chance balanced accuracy is {fmt(1/n)}. State 0 precedes the transformer stack. State 6 was fixed for cross-model comparison. The aligned phone panel uses the first {CFG['phone_prompts']} prompts and is held constant across the six-L1 analyses. All computations used the same local CPU environment. We executed the data pipeline, benchmark, pilot and progressively larger runs. The following commands reproduce the analysis from the research directory after [environment setup]({root}../REPRODUCE.md).

```bash
bash trace.sh corpus extract-smoke environment tests
bash trace.sh extract-pilot pilot extract-extended extended extract-scale scale
python -m src.record verify-{stage} python -m src.verify_real {stage}
python -m src.record index-{stage} python -m src.index_run {stage}
bash trace.sh figures-{stage}
python -m src.record report-{stage} python -m src.paper {stage}
```

## 6. Results

### Probes and depth

[Fixed-depth estimates](model_comparison.csv) · [All states and fold ranges](layerwise_metrics.csv) · [Layer plots](figures/depth.pdf)

{results}

The following [observed maxima](layerwise_metrics.csv) are exploratory, with ties resolved by first state. These are not validated layer choices.

{depth_table}

### Geometry and speaker confounding

[Per-fold geometry]({src}jepa_probes.csv) · [Matched speaker trials]({src}matched_speaker_trials.csv) · [Spectra and distances](figures/geometry.pdf) · [PCA and UMAP](figures/jepa_projection.pdf)

{distances}

Distances compare distinct prompts and match recorded gender. The within-L1 distance excludes same-speaker pairs. The silhouettes are from training speakers. The main EER uses cross-L1 impostors. Matched EER instead compares unseen same-L1, same-gender speakers with preprocessing fit on the other gender. It is a separate, harder-to-interpret distribution shift.

### Full-strength transformations

[All strengths](transport_comparison.csv) · [Fold means]({src}transport_folds.csv) · [Trade-offs](figures/tradeoff.pdf) · [Directed pairs](figures/directions.pdf) · [Before and after](figures/before_after.pdf)

{method_table}

Paired differences at full strength use OT minus centroid. Each entry gives the mean ± sample SD across folds. pp means percentage points. [Effect table]({src}paired_effects.csv)

{delta_table}

The following [post hoc diagnostic]({src}joint_effects.csv) counts states with lower energy and no decrease in either target rate or prompt recall. Each state contributes once per method. The counts are correlated comparisons, not independent wins.

{joint_table}

## 7. Discussion

**H1 and H4.** The probes vary with depth. At the fixed comparison state, Speech-JEPA led on {win} among neural encoders. Its speaker silhouette was {j.speaker_silhouette:.3f} and its L1 silhouette was {j.l1_silhouette:.3f}. [The fold measurements]({src}jepa_probes.csv) give no basis for attributing clusters solely to accent. Same-L1 verification and matched distances test residual speaker structure. They do not prove disentanglement.

**H2 and H3.** Relative to the centroid shift, full-strength entropic transport on Speech-JEPA changed target rate by {(je.target_rate-jc.target_rate)*100:+.2f} pp and retrieval by {(je.retrieval-jc.retrieval)*100:+.2f} pp. Gaussian OT changed energy by {jg.energy-jc.energy:+.3f} and retrieval by {(jg.retrieval-jc.retrieval)*100:+.2f} pp. [Source]({src}paired_effects.csv). {sentence} Lower paired error alone can reward contraction toward the target population. Loss of within-gallery distinctions is a possible explanation for worse recall. That mechanism has not been isolated experimentally.

**H5.** The best mid-depth phone score was {leader('phone_accuracy')}. [Speaker, prompt and phone probes](model_comparison.csv) address different aspects of information. None establishes a causal effect of JEPA pretraining or measures semantic understanding directly.

## 8. Limitations

See [limitations and NOT RUN conditions](limitations.md). Four overlapping speaker folds, familiar text in the main experiment and automatic probe scores constrain generalization. The [independent audit]({src}verification.csv.gz) made {len(ver):,} checks against saved predictions, phone counts, directional outcomes and timings, with maximum absolute discrepancy {ver.absolute_error.max():.3g}. This validates the reductions, not the assumptions behind the probes.

## 9. Conclusions

The results do not establish a consistent Speech-JEPA advantage or justify committing to a specialized JEPA conversion architecture. A high target prediction rate does not establish that the same words or speaker would survive synthesis. Keep centroid shift as a required comparator.

## 10. Recommended next experiments

Use speaker-disjoint validation to select strength at a predefined retrieval budget. Repeat on unseen prompts and a separate corpus. Compare content-conditioned transport with the same controls. Consider synthesis only alongside intelligibility, identity and blinded accent judgments.
"""
    (dest / "experiment_report.md").write_text(main)
    print("Rendered", stage, dest / "experiment_report.md")


if __name__ == "__main__":
    write(sys.argv[1])
