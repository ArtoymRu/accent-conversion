"""Regenerate narrative checkpoints from laboratory records and verified reductions."""

import json
from pathlib import Path
from .entries import update

SCALE_STATUS = "Full-panel per-encoder JEPA and HuBERT experiments completed; see [per-model records](pause.md). The five-encoder comparative analysis is incomplete and paused."


def refresh_scale_status():
    update(Path("results/research_journal.md"), "## Scale\n\n" + SCALE_STATUS + "\n")


def run():
    import pandas as pd
    import pyarrow.parquet as pq
    from .corpus import CHECKS
    from .real import OUT, LOG, panel
    corpus = pd.concat(
        [
            pq.read_table(
                Path("cache/raw") / (s + ".parquet"),
                columns=["speaker_id", "utterance_id", "transcript"],
            ).to_pandas()
            for s in CHECKS
        ]
    )
    shared = corpus.groupby("utterance_id").filter(
        lambda g: g.speaker_id.nunique() == corpus.speaker_id.nunique()
    )
    mismatch = shared.groupby("utterance_id").transcript.nunique()
    mismatch.rename("transcription_variants").to_csv(LOG / "transcript_audit.csv")
    df = panel("scale")
    pilot = panel("pilot")
    first = pd.read_csv(LOG / "original/runtime_benchmark.csv").query("model!='mfcc'")
    j = pd.read_csv(OUT / "pilot/jepa_probes.csv").query("layer==6").balanced_accuracy
    mid = pd.read_csv(OUT / "pilot/model_comparison.csv").set_index("model")
    t = (
        pd.read_csv(OUT / "pilot/transport_comparison.csv")
        .query("model=='jepa' and layer==6 and strength==1")
        .set_index("method")
    )
    checks = pd.read_csv(OUT / "pilot/verification.csv.gz")
    audit = json.loads((OUT / "environment.json").read_text())
    failure = LOG / "runs/extended-mappings-jepa/stderr.txt"
    text = f"""# Research journal · Speech-JEPA and accent transport

Entries follow the actual order of the run. The [execution ledger](logs/execution.csv) records UTC timestamps. See [historical provenance](logs/original/README.md) for the distinction between exploratory and instrumented runs. This journal is regenerated from artifacts by [src/journal.py](../src/journal.py). The [protocol](../REPRODUCE.md) records the design.

## Starting point

We kept the earlier [synthetic vectors](pilot/synthetic/) and [unpaired acoustic results](acoustic/mfcc/) intact. The acoustic table lacked prompt IDs. It could not tell us whether a transformed vector still picked out the same sentence in another voice. We chose to recompute MFCC on exactly the same recordings as the neural encoders.

The [machine](environment.json) exposed {audit['available_cpus']} logical CPUs with a {int(audit['cpu_max'].split()[0])/int(audit['cpu_max'].split()[1]):g}-core quota and {int(audit['ram_max'])/2**30:g} GiB of RAM. We used sequential CPU inference. The [audit](logs/audit.md) established the Speech-JEPA objective from the authors' code and model card. A separate publication for these exact weights remains unverified.

## Finding comparable recordings

We found a [manual derivative](../SOURCES.md) with time-aligned perceived phones. There were {len(corpus):,} scripted recordings and {len(mismatch)} shared prompt IDs. Reading the texts changed the plan. {(mismatch>1).sum()} shared IDs had more than one transcription. Some differences were contractions. One alternated between *quietly* and *quickly*. Accepting these pairs would make apparent content errors ambiguous. We retained {df.prompt.nunique()} exact matches and {len(df):,} eligible files. [Transcript audit](logs/transcript_audit.csv) · [Sampling frame](dataset_manifest.csv)

## First real recordings

We processed the [same sample](logs/benchmark_sample.csv) twice per frontend. The [first benchmark](logs/original/runtime_benchmark.csv) measured neural forwards between {first.forward_s.min():.2f} and {first.forward_s.max():.2f} seconds per file and maximum repeat error {first.max_repeat_error.max():g}. We stored mean vectors and retained frames at annotated phone centers for the initial prompt panel. The later [logged repeat](runtime_benchmark.csv) also checked exact agreement against the original cache. Timing varies with machine load. Private archive export overlapped the logged JEPA benchmark.

## A split can change the story

In the [Speech-JEPA pilot](pilot/jepa_probes.csv), mid-depth L1 accuracy ranged from {j.min():.1%} to {j.max():.1%} across held-out speaker folds. A single split could have told either a disappointing or a spectacular story.

At mid-depth Speech-JEPA scored {mid.loc['jepa','balanced_accuracy']:.1%} on L1 versus {mid.loc['hubert','balanced_accuracy']:.1%} for HuBERT. But cross-L1 prompt retrieval reversed the order at {mid.loc['jepa','cross_r1']:.1%} versus {mid.loc['hubert','cross_r1']:.1%}. The question mattered. [Pilot comparison](pilot/model_comparison.csv)

## Completed {len(pilot)}-recording pilot

The [pilot](pilot/layerwise_metrics.csv) used {pilot.speaker.nunique()} speakers and {pilot.prompt.nunique()} prompts. At state 6 data2vec retrieved the matching prompt in {mid.loc['data2vec','cross_r1']:.1%} of searches. Its phone accuracy was {mid.loc['data2vec','phone_accuracy']:.1%}, below Speech-JEPA at {mid.loc['jepa','phone_accuracy']:.1%}. Matching two readings of a sentence and classifying individual phones measure different properties.

The strongest warning came from [transport](pilot/transport_comparison.csv). For Speech-JEPA at state 6 the target rates were {t.loc['Centroid','target_rate']:.1%} after centroid shift and {t.loc['Entropic OT','target_rate']:.1%} after entropic transport. Recall@1 was {t.loc['Centroid','retrieval']:.1%} and {t.loc['Entropic OT','retrieval']:.1%} respectively. Entropic transport reduced paired error while losing many nearest-neighbor matches. A single score would obscure the trade-off.

[Fold estimates](pilot/transport_folds.csv) · [Paired effects](pilot/paired_effects.csv) · [Figures](pilot/figures/) · [Original console output](logs/inference_pilot.txt)

## Can this be rerun if a host disappears?

A pinned revision identifies bytes but cannot keep a third-party host online. We added an [offline export](../REPRODUCE.md#private-offline-preservation). The [pilot manifest](logs/pilot.sha256) lists {len((LOG/'pilot.sha256').read_text().splitlines()):,} verified files. An initial cross-device hard-link failure led to a copy fallback. Staging should be copied to separate storage for an independent backup.

## Replaying the analysis

We retained the exploratory logs and added per-process commands, source hashes, timestamps, separate stdout and stderr, split indexes and predictions. The [independent check](pilot/verification.csv.gz) performed {len(checks):,} comparisons. Maximum absolute discrepancy was {checks.absolute_error.max():.3g}. The most stringent comparisons use the per-sample predictions, while transport is independently aggregated from the directed-pair evaluations.

## First numerical failure

The [original extension run](logs/runs/extended-mappings-jepa/stderr.txt) stopped rather than accepting a Sinkhorn coupling outside tolerance. We preserved the original error and added a log-domain dual Newton fallback that solves the same training-only problem without changing epsilon or the stopping tolerance. The failed attempt contributes no reported metric.
"""
    for stage in ["extended", "scale"]:
        d = OUT / stage
        if not (d / "verification.csv.gz").exists():
            if stage == "scale":
                text += "\n## Scale\n\n" + SCALE_STATUS + "\n"
            else:
                text += f"\n## {stage.title()}\n\nVerified comparative analysis — NOT RUN.\n"
            continue
        m = pd.read_csv(d / "model_comparison.csv").set_index("model")
        t = (
            pd.read_csv(d / "transport_comparison.csv")
            .query("model=='jepa' and layer==6 and strength==1")
            .set_index("method")
        )
        records = panel(stage)
        text += f"""
## {stage.title()} · {len(records):,} recordings

With {records.l1.nunique()} L1s and {records.prompt.nunique()} prompts, Speech-JEPA reached {m.loc['jepa','balanced_accuracy']:.1%} mid-depth L1 accuracy. The best mid-depth neural cross-L1 retrieval was {m.drop('mfcc').cross_r1.max():.1%} for {m.drop('mfcc').cross_r1.idxmax()}. The gallery size varies with the prompt count, so absolute recall is not directly comparable between panels.

At the same JEPA state, recall after centroid shift was {t.loc['Centroid','retrieval']:.1%}, compared with {t.loc['Gaussian OT','retrieval']:.1%} for Gaussian OT and {t.loc['Entropic OT','retrieval']:.1%} for entropic OT. [Model metrics]({stage}/model_comparison.csv) · [Transport]({stage}/transport_comparison.csv) · [Verification]({stage}/verification.csv.gz)
"""
    journal = OUT / "research_journal.md"
    if journal.exists():
        old = journal.read_text()
        # Preserve the separately recorded pause and conditional experiments.
        for marker in ("## Paused after HuBERT", "## CLP-01 · Frozen conditional prediction"):
            if marker in old:
                text = text.rstrip() + "\n\n" + old[old.index(marker):]
                break
    journal.write_text(text)


if __name__ == "__main__":
    import sys
    refresh_scale_status() if "--status-only" in sys.argv else run()
