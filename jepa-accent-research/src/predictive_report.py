"""Generate predictive-mechanism report and bounded journal entry from verified outputs."""
import importlib.metadata as meta
import json,platform
from pathlib import Path
import pandas as pd
from .entries import update
from .journal import refresh_scale_status

R=Path('results')


def table(df):
    cols=list(df.columns)
    def value(v):return f'{v:.4f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(value(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))


def main():
    verification=pd.read_csv(R/'predictive_verification.csv');assert verification.passed.all() and len(verification)==4
    c=pd.read_csv(R/'tlp03/summary.csv');ctx=pd.read_csv(R/'tlp04/summary.csv');effects=pd.read_csv(R/'tlp04/effects.csv')
    external=pd.read_csv(R/'tlp05/summary.csv');seed=pd.read_csv(R/'tlp06/effects.csv')
    extgate=json.loads((R/'tlp05/gate.txt').read_text());seedgate=json.loads((R/'tlp06/gate.txt').read_text())
    assert not extgate['retrieval_saturation_transferred'] and not seedgate['feasible']
    records=[]
    for p in sorted((R/'logs/runs').glob('*/run.json')):
        name=p.parent.name
        if name.startswith(('tlp03-','tlp04-','tlp05-','tlp06-','predictive-')):
            d=json.loads(p.read_text())
            if 'elapsed_s' in d:records.append(dict(run=name,exit=d['exit_code'],seconds=d['elapsed_s']))
    timing=pd.DataFrame(records);timing.to_csv(R/'predictive_execution.csv',index=False)
    experiments=timing[timing.run.str.startswith(('tlp03-corrupt','tlp04-smoke','tlp04-context','tlp04-radius','tlp05-external','tlp06-seeding'))]
    env=dict(python=platform.python_version(),packages={p:meta.version(p) for p in ['torch','transformers','numpy','scipy','pandas','huggingface_hub','pyarrow']})
    (R/'predictive_environment.txt').write_text(json.dumps(env,indent=2)+'\n')
    corruption=c.query("source=='predicted' and ((family in ['identity','reverse']) or (family=='smoothing' and strength==1)) and metric in ['nmse','velocity','gap_hit']")
    context=ctx.query("method=='Released' and metric in ['nmse','velocity','variance']").pivot(index=['horizon','condition'],columns='metric',values='mean').reset_index()
    contrast=effects.query("method=='Released' and horizon==8 and lhs=='bilateral' and metric in ['nmse','velocity']")[['lhs','rhs','metric','mean','low','high']]
    ex=external.query("source=='predicted' and metric in ['nmse','velocity','gap_hit','delta_gap_hit']")[['family','metric','mean','low','high']]
    se=seed.query("region=='inner' and metric in ['nmse','velocity']")[['method','baseline','metric','mean','low','high']]
    backup=json.loads((R/'predictive_backup.txt').read_text()) if (R/'predictive_backup.txt').exists() else None
    if backup and backup.get('roundtrip_verified'):
        backuptext=f"Private bucket `{backup['bucket']}`, immutable prefix `{backup['prefix']}`: {backup['files']} files, {backup['bytes']:,} bytes. Every file was downloaded again and verified by SHA-256. Manifest digest `{backup['manifest_sha256']}`. [File inventory](predictive_backup_files.csv)."
    else:
        backuptext=f"**Private off-host backup is incomplete.** Expected payload: {backup['files']} files, {backup['bytes']:,} bytes; 376 latent-feature NPZs plus source, configs, notices and manifests, no raw audio or weights. The new prefix `{backup['prefix']}` has 64 observed files and no completed remote checksum manifest. Hub upload redirected to `{backup['blocked_host']}`; automatic approval review rejected allowing that destination because the private payload was not explicitly authorized to S3. The client was stopped (recorded exit−15). All local files still match the staged SHA-256 manifest; no remote roundtrip verification is claimed. [Planned inventory](predictive_backup_files.csv). The older verified HF snapshot is unchanged. Explicit approval for this signed transfer host is required before retrying a new immutable prefix."
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for root, data, methods, category in [
        (R/'tlp05', external.query("source=='predicted'"), ['identity','constant'], 'family'),
        (R/'tlp06', pd.read_csv(R/'tlp06/summary.csv').query("region=='inner'"), ['Boundary','gamma0.0','gamma0.25','gamma1.0'], 'method')]:
        fig,axes=plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
        for ax,metric in zip(axes,['nmse','velocity','gap_hit'] if category=='family' else ['nmse','velocity','center_cosine']):
            q=data[data.metric==metric].set_index(category).loc[methods]
            ax.bar(methods,q['mean'],yerr=[q['mean']-q.low,q.high-q['mean']],capsize=3)
            ax.tick_params(axis='x',rotation=25);ax.set_title(metric)
        fig.savefig(root/'readouts.png',dpi=180);fig.savefig(root/'readouts.pdf');plt.close(fig)
    text=f'''# Understanding and controlling predictive speech representations

## Outcome

The released Speech-JEPA predictor depends on the distribution of available context,
not only the number of visible tokens. The effect varies with gap duration. The
small frozen mask-seeding mechanism failed decisively. No controllable translation,
accent conversion, independent speaker control or original method is established.
Metric validity remains a prerequisite to the broader predictive-control direction.

## 1. What actually ran

* Recovery: compact private snapshot restored, then JEPA-only predictor/EMA files;
  all selected files matched the pinned SHA-256 manifest. No five-encoder restart.
  Initial proxy denial was resolved by the user applying network grants. A subsequent
  read-only default Xet cache failure was resolved with HF_HOME/HF_XET_CACHE under
  /workspace. Both failures and the successful retries are retained in logs.
* TLP-03: all 28 perturbation settings ×2 query sources ×96 examples (5,376 rows),
  no new encoder inference. Protocol committed before evaluation.
* TLP-04: frozen 24 recordings, 12 speakers, 2 familiar development prompts, 3 horizons,
  4 context conditions = 288 interventions and 576 scored model/baseline rows.
  A separate 2-recording, 24-condition smoke run preceded the main run.
* TLP-04-RADIUS: original decoder on two synthetic visible latent contexts for
  six gap lengths. This is a structural verification, not a speech experiment.
* TLP-05: one locked external test, 64 LibriSpeech recordings, 8 speakers, 8 candidates
  per same-speaker gallery. No external tuning or second external experiment.
* TLP-06: frozen 32-frame query-seeding falsifier, 24 recordings, 3 strengths and a
  boundary baseline, scored on whole gaps and 10 inner frames. No training.

[Execution ledger](predictive_execution.csv) · [Independent checks](predictive_verification.csv)
· [Environment](predictive_environment.txt). Commands, UTC timestamps, source commits,
checkpoint revisions, source-file hashes and raw stdout/stderr are in each recorder
run. Numerical recomputation is not independent personnel/hardware reproduction.
Torch {env['packages']['torch']} differs from the historical host; all 24 original
160ms full-context predictions and clean targets matched within the locked 1e-4
absolute tolerance. [Measured discrepancies](tlp04/prior_parity.csv).

## 2. TLP-03: what metrics reward

[Protocol](../research/TLP03.md) · [Per-example outputs](tlp03/individual.csv.gz)
· [Speaker/fold reductions](tlp03/speaker.csv) · [Paired intervals](tlp03/summary.csv)
· [Negative-control checks](tlp03/verification.csv).

{table(corruption[['family','strength','metric','mean','low','high']])}

Reversal reduced predicted-gap R@1 by 13.54 percentage points (paired 95% CI
−21.88 to−5.21). It therefore FAILED the preregistered practical-insensitivity
criterion (within ±5 points). Do not call flattened retrieval invariant. A constant
query retained 97.92% retrieval while its velocity and temporal variance became zero.
Mean-pooled retrieval and temporal variance are permutation invariant by construction;
the implementation checks are not scientific discoveries. Clean-query reversal
still retrieved 95.83%, separating metric behavior from predictor error.

The historical retrieval already uses the predicted gap alone, not unchanged
surrounding frames. Direct score concatenation cannot explain these results.
Both query and target nonetheless carry contextual information from their encoders.
The identity
`||H-T||² = L||mean(H)-mean(T)||² + ||center(H)-center(T)||²`
explains why static components can matter. For a constant query, target residual
energy also affects rankings. These experiments do not prove a unique indirect
context shortcut or local phonetic reconstruction.

Keep normalized error, first-difference cosine and centered sequence cosine for
subsequent tests; retain variance as a collapse diagnostic and retrieval as a weak
recording/text identity proxy. Error alone is not intelligibility. Velocity and
centered cosine assign zero to constants by stated convention. All frames are
aligned; no learned alignment or DTW parameter was selected.

![All controlled strength curves](tlp03/corruption_curves.png)

Velocity cosine and centered cosine are invariant to positive rescaling of the
centered trajectory: mean shrinkage preserves their values until the constant
endpoint. They cannot detect amplitude collapse by themselves. Pair them with
normalized error and variance; this invariance is also mathematical, not novel.

The curves include disjoint local swaps, progressive shrinkage toward the gap mean,
RMS-controlled noise and edge-replicated displacement. Smoothing variance follows
(1−a)² by construction. Seeds are averaged within speaker before descriptive 2,000
speaker-bootstrap intervals; prompts shared across speakers remain a dependency.

## 3. TLP-04: context availability and missing-span duration

[Locked design](../research/TLP04.md) · [Config](../configs/tlp04.json)
· [Cohort](tlp04/manifest.csv) · [All paired effects](tlp04/effects.csv)
· [Individual scores](tlp04/individual.csv) · [Speaker results](tlp04/speaker.csv)
· [Fold results](tlp04/fold.csv).

All unavailable raw samples were erased before processor normalization, group
normalization and convolution. A frame was visible only if its full 400-sample
receptive field lay in retained audio. All 288 interventions passed exact hidden-
sample substitution. Clean EMA targets were computed separately and were identical
across availability conditions within each horizon. Original timing and utterance
length stayed fixed. The all-retained sham checks processor identity; original
full-context parity additionally checks the complete prediction route.

Bilateral exposes 16 tokens per side; left-only/right-only expose 32 on one side.
Full context is a separate volume contrast. The two-island bilateral raw support
contains 80 more samples than one contiguous 32-token island, despite exactly equal
key counts; input normalization and acoustic composition remain confounders for
interpreting the source of the availability effect. No hidden audio is reused.

{table(context)}

Horizon units above are frames; nominal strides are 80, 160, 320 ms and raw erased
supports are 85, 165, 325 ms. At 160 ms, the locked paired contrasts are:

{table(contrast)}

Bilateral context improves error and velocity versus both one-sided conditions at
160 ms and 320 ms. At 80 ms the error contrasts are ambiguous. Left-versus-right effects
are horizon dependent; do not claim universal past-context superiority. Full context
helps relative to short bilateral context, but this contrast changes information
volume. Error is not monotonic in gap length on this small cohort. No optimal
training span or causal explanation is identified. All baseline outputs and
negative/ambiguous speaker effects remain in the raw tables; no selection followed
these results. These are paired model-input interventions, not independent controls
of linguistic content and speaker identity.

![Context and horizon results](tlp04/context.png)

```mermaid
flowchart LR
 A[Retain acoustic support] --> B[Erase unavailable raw samples]
 B --> C[Processor and convolution]
 C --> D[Visible student states with original positions]
 D --> E[Released decoder and mask queries]
 E --> F[Score only predicted gap]
 G[Separate original recording] --> H[Clean EMA target]
 H --> F
```

Context identity swaps and pitch/rate changes did not run: the current evidence
concerns availability, and the earlier requested-L1 readout failed. Matched-context
construction and sham-splice controls need a separately locked experiment.

### Decoder support limit

[Protocol](../research/TLP04_RADIUS.md) · [Framewise outputs](tlp04_radius/influence.csv).
Four kernel-7 convolutions have radius 12. With the extra excluded neighbor on each
side, gaps of 24, 32, 48 frames contain 2, 10, 26 interior positions beyond every visible
state's support. Those outputs were exactly unchanged under different synthetic
contexts. This verifies a predictable architecture constraint, not a new theorem.
Global context in visible transformer tokens does not reach those inner mask tokens
through this released decoder. The corresponding inner outputs were also exactly
constant over time in all 24 unseeded 32-frame speech predictions.

![Decoder support audit](tlp04_radius/radius.png)

## 4. External validation: narrow transfer gate not passed

[Protocol](../research/TLP05.md) · [Locked cohort](tlp05/manifest.csv)
· [Data checks](tlp05/data_checks.txt) · [Speaker results](tlp05/speaker.csv)
· [Summary](tlp05/summary.csv) · [Gate](tlp05/gate.txt).

The inspected VCTK 0.92 loader pointed to a whole-corpus ZIP, and a bounded licensed
audio subset was not established from the inspected mirrors. We instead used the
CC BY 4.0 LibriSpeech test.clean shard at pinned revision 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1
(350,452,636 bytes, not the full 61 GB dataset). The first 8 eligible speakers and their
first 8 eligible 2–6 s clips were chosen by fixed metadata rules before inference.
No L2 transcript overlap was permitted. Every hidden-sample exclusion check passed.
LibriSpeech differs from L2-ARCTIC recording/content conditions but is a pretraining
source for the model: this is not established out-of-pretraining-domain generalization.
No regional-accent/L1 equivalence or matched-passage speaker intervention is claimed.

{table(ex)}

The frozen primary criterion required lower 95% CI for constant-minus-original R@1
above −5 points and a velocity loss above .1. The R@1 interval was −9.375 to 0 points,
so the gate was **NOT PASSED**. High retrieval with zero dynamics persisted
qualitatively, but the precise noninferiority-like generalization claim remains
unconfirmed. The clean-target constant control was secondary and cannot rescue the
failed primary gate. No additional external analysis was tuned after this result.

![External fixed readouts](tlp05/readouts.png)

## 5. TLP-06: attempted control mechanism and rejection

[Preregistered formulation](../research/TLP06.md) · [All effects](tlp06/effects.csv)
· [Individual scores](tlp06/individual.csv) · [Gate](tlp06/gate.txt).

For each hidden position, interpolate the nearest visible student boundary states,
normalize to the learned mask token's RMS and add it to that mask query:
`q_i = m + gamma * RMS(m) * B_i / (RMS(B_i)+epsilon)`.
Gamma 0, .25, 1 were locked; gamma 0 exactly reproduced the original decoder. Only
original visible audio entered these queries. This supplies context to a region
that the original convolutional head cannot reach. Every acoustic substitution
check passed. Inference uses one encoder, O(Ld) query construction and the original
decoder; no training pairs or target speech are needed at inference.

{table(se)}

Both strengths failed the fixed feasibility gate. At gamma 1 the inner normalized
error increased by 4.589 against the unchanged predictor and 3.550 against boundary
interpolation. Small positive velocity against a constant baseline did not translate
to quality, and velocity remained worse than interpolation. Out-of-distribution
query geometry is a possible explanation, not a demonstrated cause. The experiment
rejects this specific parameter-free seeding rule; it does not reject all conditioning.
No strength was selected for a later test and no external corpus was reused.

```mermaid
flowchart LR
 A[Visible boundary student states] --> B[Timed interpolation and RMS scaling]
 B --> C[Seed original mask queries]
 C --> D[Frozen pretrained decoder]
 D --> E[Whole and blind-interior scoring]
 F[Original queries and boundary baseline] --> E
 E --> G[Feasibility gate failed]
```

![Mask-seeding blind-interior results](tlp06/readouts.png)

## 6. Scientific contribution, candidates and cheapest next decision

Nontrivial empirical findings are the gap-retrieval/dynamics dissociation and the
horizon-dependent effect of context layout at equal key count. The exact algebraic
invariances and decoder radius are engineering facts, not original contributions.
The external statistical gate and direct mask-seeding mechanism both failed.
There is no supported original method to publish yet.

The strongest remaining *hypothesis* is support-aware, calibrated conditioning of
the original predictive queries. One candidate is `q_i=m+U V B_i`, with rank 8 and
12,288 trainable parameters, frozen encoder/decoder, and a training-only masked
prediction loss plus a conservative residual penalty. It directly conditions the
predictor rather than editing pooled embeddings. This session does not authorize
scientific conclusions from that proposal. It needs retained context at inference,
clean teacher targets only during fitting, O(Ldr) extra work and O(dr) parameters.
ContentVec and conditional infilling already establish conditioning; a low-rank
map alone has no proven novelty. The finite support constraint motivates the
location of conditioning, while the failed RMS seeding motivates testing calibration.

The [next frozen decision protocol](../research/TLP06_NEXT.md) first asks whether
correct acoustic conditioning beats equal-capacity constant and shuffled-context
controls on disjoint validation speakers/prompts. If not, stop before test inference.
Only then could matched-text speaker contexts and independently valid content/
speaker readouts establish useful controllability. No new model is trained simply
to complete the roadmap. Translation, accent control and speaker preservation
remain untested long-term objectives.

## 7. Literature and publication assessment

[Updated review](../research/LITERATURE_REVIEW.md) · [Captured sources](literature/paper_metadata.txt).
PMLR source records verify data2vec and ContentVec (ICML 2022) and data2vec2.0
(ICML 2023), including authors, titles and pagination. Author repositories and
arXiv metadata verify mechanism claims; dates of preprints are kept separate from
venue publication. The initial 404 paths and APC index miss are retained; they do
not imply absence of work. Voicebox, HuBERT, WavLM, CPC and wav2vec2.0 metadata
were checked, with explicit limits on newly verified venues. This was a targeted
check, not an exhaustive priority search; temporal metric priority remains open.

Contextual latent prediction, conditional masked learning and infilling have direct
precedents. The current findings do not yet support an original-method submission
to INTERSPEECH, ICASSP or a journal. A focused study would need stronger independent
replication and a useful mechanism beyond expected context-access behavior. The
research direction remains predictive control, not an assumed metric-only paper.

## 8. Costs, preservation and remaining limitations

Timed scientific extraction/evaluation/audit invocations total **{experiments.seconds.sum():.2f} s**
({experiments.seconds.sum()/60:.2f} min), including the separate smoke run and synthetic
decoder audit. All recorded continuation invocations, including recovery failures,
preparation, checks, figures and available backup/report stages, total
{timing.seconds.sum():.2f} s at generation time. [Per-process timings](predictive_execution.csv).
Development and direct downloads were not separately timed; never treat the ledger
as the entire session duration. The L2 test partition (64,688,921 bytes) was downloaded
before checking source_split and was not needed; it is not counted as an experimental
cohort. Only the train/validation partitions supplied the 24 selected clips. No paid
compute, foundation training, waveform synthesis or baseline sweep ran.

{backuptext}

After a complete roundtrip-verified backup, restore with `HF_HOME=/workspace/hf-cache
HF_XET_CACHE=/workspace/hf-cache/xet python restore_predictive.py --out
cache/recovered-predictive`. The restore tool currently refuses the incomplete
snapshot, so use the preserved local cache. The public Git branch contains
no raw audio, private NPZ tensors, weights or credentials. The older snapshot is
unchanged. New arrays are private, with dataset notices and locked source material.

Limitations: one pretrained release; tiny repeatedly inspected developmental cohort;
only 2 development prompts; shared-prompt dependencies beyond speaker bootstrap;
context-dependent, time-normalized teacher targets; token-count rather than exact
raw-sample-count matching; no isolated normalization ablation; no phonetic alignment or center-silence exclusion
beyond paired gaps and recorded RMS; a small external
cohort with a failed narrow transfer gate; no verified attribute evaluator;
synthetic decoder influence checks are not speech-quality evidence. All negative
and ambiguous outcomes are retained.
'''
    (R/'PREDICTIVE_MECHANISM_REPORT.md').write_text(text)
    refresh_scale_status()
    update(R/'research_journal.md',f'''## TLP-03–06 · Predictive mechanism continuation

Initial private recovery failed at the network proxy and then at the default
read-only Xet cache; after the user applied grants and a workspace cache path,
the compact and JEPA-only model snapshots passed SHA-256 checks. All failure logs
remain. No paused five-encoder run restarted.

TLP-03 evaluated96 saved gaps: reversal reduced retrieval 98.96%→85.42%, rejecting
the frozen reversal-insensitivity criterion; constant predictions retained 97.92%
with no temporal dynamics. TLP-04 ran 288 matched availability/horizon interventions
on 24 recordings, with exact raw-sample exclusion and original-forward parity.
Bilateral benefit varied with horizon. The decoder support audit confirmed its
known finite context reach; this is not architectural novelty.

The single-use 64-recording external test failed its locked 5-point transfer
criterion despite 95.31% constant retrieval. TLP-06's fixed mask-seeding mechanism
also failed; both strengths increased error. No new training, synthesis or
validated attribute control. [Report](PREDICTIVE_MECHANISM_REPORT.md) · [Checks](predictive_verification.csv)
· [Actual clocks](predictive_execution.csv) · [Next frozen gate](../research/TLP06_NEXT.md).

{backuptext}
''')
    print('Generated verified report and bounded journal entry; source tables unchanged.')


if __name__=='__main__':main()
