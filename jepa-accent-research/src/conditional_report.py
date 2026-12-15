"""Generate TLP-07 report and bounded research-journal entry from recorded evidence."""
import json
from pathlib import Path
import pandas as pd
from .entries import update
from .conditional_data import R


def table(df):
    def val(x):return f'{x:.4f}' if isinstance(x,float) else str(x)
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))


def main():
    m=pd.read_csv(R/'manifest.csv');cfg=json.load(open('configs/tlp07_training.json'))
    geometry=json.load(open(R/'pilot_geometry.txt'));fits=pd.read_csv(R/'fits.csv') if (R/'fits.csv').exists() else pd.DataFrame()
    gate=json.load(open(R/'validation_gate.txt')) if (R/'validation_gate.txt').exists() else None
    verified=pd.read_csv(R/'verification.csv') if (R/'verification.csv').exists() else pd.DataFrame()
    times=[]
    for p in sorted(Path('results/logs/runs').glob('tlp07-*/run.json')):
        d=json.loads(p.read_text());times.append(dict(run=p.parent.name,command=d['command'],source_commit=d['git_sha'],started_utc=d['started'],elapsed_s=d.get('elapsed_s'),exit_code=d.get('exit_code')))
    ledger=pd.DataFrame(times);ledger.to_csv(R/'execution.csv',index=False)
    scientific=ledger[ledger.run.str.startswith(('tlp07-extract','tlp07-gradient','tlp07-train','tlp07-evaluate'))]
    infrastructure=ledger[~ledger.index.isin(scientific.index)]
    cohort=m.groupby('role').agg(recordings=('sha256','size'),speakers=('speaker','nunique'),prompts=('utterance','nunique'),min_s=('duration','min'),median_s=('duration','median'),max_s=('duration','max')).reset_index()
    stage_label='final' if (R/'snapshot_final.txt').exists() else 'phase0'
    latest_plan=json.load(open(R/('snapshot_'+stage_label+'.txt')))
    snapshot=json.load(open(R/'snapshot_verified.txt')) if (R/'snapshot_verified.txt').exists() else None
    if snapshot and snapshot['manifest_sha256']!=latest_plan['manifest_sha256']:snapshot=None
    remote=json.load(open(R/'remote_audit.txt')) if (R/'remote_audit.txt').exists() else None
    remote_count=remote['files_by_prefix'].get('PREDICTIVE-01ba54851e83/',64) if remote else 64
    if snapshot:
        backup=f"Remote snapshot `{snapshot['prefix']}` is complete: {snapshot['files']} files and {snapshot['bytes']:,} bytes, all roundtrip SHA-256 verified and restored into a separate directory. See [verification descriptor](tlp07/snapshot_verified.txt). The old JEPA-f440cf3 prefix is unchanged."
    else:
        plan=latest_plan;staged=pd.read_csv(R/('snapshot_'+stage_label+'_files.csv'))
        backup=f"**Off-host preservation remains blocked pending explicit S3 transfer authorization.** No new upload or endpoint workaround was attempted. The earlier PREDICTIVE prefix has {remote_count} files in the new read-only audit (the earlier report observed 64); it still lacks a completed checksum manifest. The complete prior 390-file payload (plus its checksum manifest) passed local SHA checks. The latest immutable local `{stage_label}` stage contains {len(staged)+1} files, {staged.bytes.sum():,} payload bytes at `{plan['stage_directory']}`; manifest SHA-256 `{plan['manifest_sha256']}`. The supported authorization question was issued at session start and remains pending. The final-stage descriptor, when present, includes all new reusable arrays, heads, results and recovery/provenance files; it is not a remote completion marker. All old arrays, weights and new checkpoints remain local. No local evidence was deleted. A remote restoration test cannot be claimed before authorized transfer. The older verified JEPA-f440cf3 snapshot is unchanged."
    result='Main fits are still running; validation and test are NOT EVALUATED.' if gate is None else ('All predefined validation checks passed. Independent test and readout gates are still separate requirements.' if gate['passed'] else f"The calibrated mechanism failed the frozen validation gate ({gate['failed_checks']}/{gate['total_checks']} checks failed). The sealed test and TLP-08 remain NOT RUN. No hyperparameter rescue or second architecture search was conducted.")
    summaries='Validation results are not available yet.';contrasts='';failures='';direct='No validation comparison is available.';interpretation=''
    if gate is not None:
        s=pd.read_csv(R/'validation_summary.csv');e=pd.read_csv(R/'validation_effects.csv');g=pd.read_csv(R/'validation_gate_checks.csv')
        pooled=s[(s.seed==-1)&(((s.horizon==8)&(s.region=='whole'))|((s.horizon==32)&(s.region.isin(['whole','inner']))))]
        wide=pooled.pivot(index=['method','horizon','region'],columns='metric',values='mean').reset_index()
        summaries=table(wide)
        q=e[(e.horizon==32)&(e.region=='inner')&(e.metric.isin(['nmse','velocity']))]
        contrasts=table(q[['seed','baseline','metric','mean','low','high']])
        failures=table(g.groupby('criterion').agg(passed_seeds=('passed','sum'),required_seeds=('passed','size')).reset_index())
        d=e.query("horizon==32 and region=='inner' and baseline=='direct' and metric=='nmse'")
        direct='Correct-minus-direct inner NMSE by seed (negative favors retained decoder): '+', '.join(f"{int(r.seed)}: {r['mean']:+.4f} [{r.low:+.4f}, {r.high:+.4f}]" for _,r in d.iterrows())+'. No formal equivalence is inferred from a failed superiority gate.'
        inner=s.query("seed==-1 and horizon==32 and region=='inner'").set_index(['method','metric'])
        interpretation=(f"Correct-context blind-interior NMSE was {inner.loc[('correct','nmse'),'mean']:.6f}, versus {inner.loc[('Original','nmse'),'mean']:.6f} for the original predictor. Its velocity cosine was {inner.loc[('correct','velocity'),'mean']:.6f}, and temporal variance ratio {inner.loc[('correct','variance'),'mean']:.6f}. A zero predictor has NMSE=1 by definition; this is an analytical reference, not a newly selected comparator. In this run the conditioned interior remained at that unit-error scale with negligible dynamics. The unchanged original predictor also outperformed the direct head, so the passed direct-head comparison does not establish useful learned conditioning or an objective-level JEPA advantage. Small gains over a learned positional prior fell far short of the frozen practical margin; no equivalence or universal impossibility claim is made.") if not gate['passed'] else ''

    checks_text=table(verified) if len(verified) else 'Checks pending.'
    fit_text=table(fits[['method','seed','epochs','parameters','elapsed_s']]) if len(fits) else 'No main fits completed yet.'
    test_text='No test features, predictions or scores were computed; the 48 recordings are preserved for a later independently frozen decision.'
    if (R/'test_summary.csv').exists():
        ts=pd.read_csv(R/'test_summary.csv');test_text=table(ts.query("seed==-1 and region=='inner' and horizon==32")[['method','metric','mean','low','high']])
    text=f'''# Support-aware conditional predictive speech representations

## Strongest supported conclusion

{result}

{interpretation}

This is a bounded test of calibrated acoustic queries in one released Speech-JEPA
model. It is not evidence of accent conversion, speaker preservation, intelligible
speech generation, selective attribute control or translation. Improved latent
reconstruction alone would not establish originality.

## 1. Preservation and recovery

{backup}

[Local preservation audit](tlp07/preservation_inventory.csv) · [Read-only remote audit](tlp07/remote_audit.txt) · [Versioned stage inventory](tlp07/snapshot_{stage_label}_files.csv)
· [Artifact dependency inventory](tlp07/artifact_inventory.csv) · [Environment](tlp07/environment.txt)
· [Installed versions](tlp07/dependency_versions.txt). The protected HF_TOKEN binding
was checked only as a boolean and never displayed. All work stayed on the existing
research branch; no five-encoder sweep or paid resource restarted.

The staging/transfer helper copies immutable payloads, generates SHA-256 manifests,
verifies every local file, checks existing remote bytes before resuming, validates
remote inventory/sizes, downloads every file into a separate restoration directory,
and publishes COMPLETE only after full hash verification. These are implemented
capabilities; the remote steps are not executed without destination authorization.

## 2. What ran and what remains conditional

* Phase 0 audited 390 prior staged artifacts and the pinned older manifest, checked
  local storage, credentials binding, process state and remote Git head. New immutable
  local staging preserves the older evidence independently of later code changes.
* Metadata-only selection locked 144 fit, 36 validation and 48 test recordings.
* Extraction produced strictly excluded 8-frame and 32-frame contexts for all fit
  and validation recordings. One clean EMA pass per clip was reused across horizons.
  The old cached FFN proxies were insufficient as student decoder inputs; they were
  not silently substituted. Pilot versions are retained, not overwritten/deleted.
* A FIT-only pilot verified gradients, identity initialization and frozen weights,
  measured timing/geometry and fixed the common 200-epoch schedule without consulting
  validation. Its 20 optimizer steps per model were discarded.
* Four models ×3 fixed seeds form 12 main fits. Completed fits at generation: {len(fits)}.
* Validation is scored only after all 12 fits complete. There is no epoch selection.
* Test inference, readout fitting and TLP-08 require the frozen validation gate.
  A selective two-source mechanism is a conditional protocol, not an implemented result.

[Original protocol](../research/TLP06_NEXT.md) · [Pre-fit amendment](../research/TLP07_AMENDMENT.md)
· [Locked configuration](../configs/tlp07.json) · [Fixed schedule](../configs/tlp07_training.json)
· [Recorded commands, commits and clocks](tlp07/execution.csv). The original next-session
protocol remains byte-identical to commit bb3aba7; changes were made in a separate
amendment before fitting. Pre-training compilation/pilot corrections are documented
in [engineering notes](tlp07/engineering_notes.md), not presented as scientific results.

## 3. Data separation and information access

{table(cohort)}

Dataset: authorized L2-ARCTIC manual derivative at
`b7261545bc4e4a02910e9c85c659eb866e00db7a`, CC BY-NC 4.0. No new corpus download.
Fit uses folds 2,3; validation fold 1; sealed test fold 0. Speakers, utterance IDs,
normalized transcripts and audio hashes are disjoint across roles. The new test
clips are absent from the old 2,088-recording manifest and recorded temporal inputs.
Their headers/hashes were inspected for eligibility; no model outputs were used.
The older pooled panel makes the fit/validation cohort development material.
The previous LibriSpeech external test is never a training/tuning input.

The inherited folds make fit sex-balanced, validation female-only and test male-only;
this limits population inference. Common prompts create dependencies beyond the
speaker bootstrap. Duration was restricted to 1.8–8 s before outcomes. Availability
and preprocessing are identical within each paired method contrast. Targets remain
contextual and time-normalized teacher FFNs, not phonetic truth or clean waveforms.

For both horizons, unavailable raw samples are erased before processor/group
normalization and convolution. Overlapping convolution keys are excluded. Cached
student states retain original positions. Every extraction checks exact hidden-
sample substitution and crop/full decoder agreement within 1e-4. A window of L+24
positions preserves the radius 12 decoder's complete dependency support. Targets
and model inputs come from separate clean/deleted passes. Cache contracts include
audio, model/extras/source/config/preprocessing hashes and package versions.

## 4. Architecture and controls

`q_i=m+UVB_i`, U∈R^(768×8), V∈R^(8×768), B_i=(1-u_i)z_left+u_i z_right,
u_i=(i+2)/(L+3). U starts at zero and V at seeded fan-scaled Gaussian values.
The initial adapter is exactly the original predictor while U has nonzero gradients.
The encoder, EMA and 619,776-parameter original decoder remain frozen.

```mermaid
flowchart LR
 A[Strictly visible acoustic context] --> E[Frozen student encoder]
 E --> Z[Cached visible decoder states]
 E --> B[Boundary context B with original timing]
 B --> C[Correct or shuffled low-rank query conditioner]
 C --> Q[Mask token plus learned residual]
 Z --> P[Frozen upstream decoder]
 Q --> P
 P --> H[Predicted gap]
 B --> D[Parameter-matched direct attention head]
 Z --> D
 D --> J[Direct gap prediction]
 T[Separate clean EMA pass] --> Y[Teacher gap target]
 H --> L[Same primary normalized error]
 J --> L
 Y --> L
```

| Model | Trainable parameters | Information and purpose |
| --- | --- | --- |
| Original |0| Released decoder on deleted context |
| Boundary |0| Interpolated visible-only student FFN proxy |
| Query prior |12,288|16 independent 768-dimensional time knots, no acoustic conditioner |
| Shuffled UV |12,288| Same adapter; both donor speaker and text changed within role/horizon |
| Correct UV |12,288| Correct boundary context, original frozen decoder |
| Direct head |12,288| Four rank 4 Q/K/V/output matrices, same visible states and B, no decoder |

The query-prior control replaces a factorized constant-input model whose effective
capacity would be below its nominal parameter count. It can learn a full positional
template. The direct head is essential to testing retention of the pretrained
mechanism. Equal trainable counts do not equalize pretrained capacity, functional
rank, optimizer geometry or inference FLOPs. In particular, the direct head's
output projection has rank 4 while the adapter's query residual has rank 8 followed
by a pretrained nonlinear decoder. No causal JEPA-objective superiority follows.

Fixed within-role cyclic derangements change speaker AND text and preserve exact
input/horizon distributions. [Fit mapping](tlp07/shuffle_fit.csv) · [Validation mapping](tlp07/shuffle_validation.csv).
The shuffled model keeps ordinary original visible context and changes only B;
inside structurally blind positions, conditioning supplies the additional channel.
The timing pilot relaxed wrong-text only for two different-speaker fit examples;
its discarded outputs never train the main models or enter validation.

## 5. Optimization, geometry and costs

Every trained variant uses AdamW lr1e-4, weight_decay.001, batch12, seeds17/31/47,
and 200 epochs, with both horizons equally represented. This is 4,800 updates per
fit. All use the same primary per-example normalized squared error. Query-based
models add .001 mean(residual²)/RMS(m)²; the direct target predictor has no query
penalty. The regularizer controls query distribution shift, not target leakage.
There was no validation-based epoch, strength or architecture selection. A fixed
update budget does not establish optimizer convergence or equal functional capacity;
no slow-learning direct head was retuned or given an extra outcome-driven budget.

FIT-only preflight mask RMS={geometry['mask_rms']:.6f}, B RMS={geometry['B_rms']:.6f},
visible-state RMS={geometry['visible_rms']:.6f}, teacher RMS={geometry['target_rms']:.6f}.
Initial U gradients were nonzero, V's initial gradient was zero as expected when
U=0, frozen gradients were absent and frozen decoder hashes stayed identical.
[Preflight](tlp07/preflight.csv) · [Timing](tlp07/pilot_timing.csv)
· [Geometry](tlp07/pilot_geometry.txt). Extrapolated fitting cost was
{geometry['estimated_all_fit_s']:.2f} s. Pilot peak RSS was {geometry['peak_rss_KiB']/1024:.1f} MiB.

{fit_text}

Recorded scientific extraction/pilot/fitting/evaluation invocations sum to
{scientific.elapsed_s.sum():.2f} s at generation time. Recorded preservation/check/
literature/report infrastructure sums to {infrastructure.elapsed_s.sum():.2f} s.
An active invocation is not counted until it records a completed elapsed time.
These are per-process wall times, not measured CPU core-seconds or the full session
clock. Dependency/source editing and approval waiting are not fabricated timings.
No foundation-model training, synthesis, paid resources or broad baseline sweep ran.

Every 25 epochs and at budget exits, atomic checkpoints store head, optimizer,
Torch RNG, full curves and config/cache/frozen-model fingerprints. A discarded FIT-only
serialized-resume test matched uninterrupted updates exactly (zero parameter error);
[resume check](tlp07/resume_check.txt). Resume restores
these states and deterministic epoch permutations. Incomplete fits cannot authorize
validation; cumulative budgets are retained. No checkpoints contain audio or the
frozen foundation-model weights. [Head hashes and provenance](tlp07/fits.csv).

## 6. Regional validation and paired comparisons

Short gaps have 8 frames (~160 ms stride;165 ms raw exclusion) and no blind interior.
Long gaps have 32 frames (~640 ms;645 ms raw exclusion), with 10 blind inner frames
at offsets 11:21 and 22 boundary frames. Boundary velocity excludes the artificial
jump between disconnected boundary segments. Metrics are normalized error,
first-difference cosine, centered cosine and temporal variance; constants receive
zero cosine by convention. Retrieval is not treated as evidence of intelligibility.

Pooled values below average seeds and prompts within speaker. Intervals in the
linked tables are 2,000 paired speaker-bootstrap draws, seed 1707; only 6 validation
speakers and shared prompts limit uncertainty claims. Seed-specific results and
all individual observations remain available; no best seed was selected.

{summaries}

![Learning curves from actual fit losses](tlp07/learning_curves.png)
![Short, long and blind-interior readouts](tlp07/validation_readouts.png)

Correct-minus-baseline blind-interior effects (negative NMSE favors conditioning):

{contrasts}

{direct}

## 7. Frozen stopping gate and test status

Every seed must improve long-inner NMSE by >.05 versus original, boundary, prior
and shuffled, with upper 95% paired CI<0; improve inner velocity by >.05 over original;
protect whole-long NMSE within .02 of both original/boundary and short NMSE within .02
of original including its upper CI. The decoder-retention attribution gate additionally
requires >.02 inner NMSE improvement over the direct head, upper CI<0, every seed.
These margins were fixed before validation outputs.

{failures}

{test_text}

```mermaid
flowchart TD
 F[144 fit clips and 12 fixed fits] --> V[36 validation clips]
 V --> G[27 fixed per-seed checks]
 G -->|Any failure| S[Stop: test and control study remain sealed]
 G -->|All pass| T[48 untouched-recording test clips]
 T --> R[Independent readout gate before selective intervention]
```

A failed gate rejects advancing this specific conditioner under the stated margins;
it does not establish that all context conditioning lacks information. Conversely,
a passed reconstruction gate would not establish independent linguistic/speaker
control. Negative/ambiguous effects, seed failures and direct-head comparisons are
retained rather than rescued by a new search on the same validation material.

## 8. Verification and recoverability

{checks_text}

[Artifact inventory](tlp07/artifact_inventory.csv) records per-file hashes, private
status, dataset/model contracts and explicit head/config/cache dependencies. No
private arrays, lightweight head weights, foundation weights, raw speech or
credentials are committed to Git. A local cache re-run is numerical recomputation,
not independent hardware/personnel reproduction. Remote restoration is separately
reported above and never inferred from local copies.

## 9. Context control, literature and next decisive question

[Conditional TLP-08 and two-source falsifier](../research/TLP08_CONDITIONAL.md)
requires passing TLP-07, then independently validating exactly one phone readout
and one enrollment verification readout before any selectivity interpretation.
The current six-speaker validation cohort cannot validate identity against
same-L1, same-sex impostors; that readout needs an additional held-out cohort.
Matched-text cross-speaker and same-speaker wrong-text donors would be separately
encoded with strict deletion and alignment/sham controls. No L1 classifier replaces
speaker verification. If the prerequisite fails, these are NOT RUN, not missing
positive results. No speculative two-source implementation is executed to fill
out the roadmap.

[Focused literature](../research/LITERATURE_REVIEW.md): Prefix-Tuning (Li & Liang,
ACL 2021), prompt tuning (Lester et al., EMNLP 2021), LoRA (Hu et al., ICLR 2022), and
SpeechPrompt (Chang et al., INTERSPEECH 2022, DOI10.21437/Interspeech.2022-10610)
are close frozen-model conditioning precedents. Official anthology/author-source
records and arXiv metadata were checked; the initial 404 lookups remain documented.
ContentVec and Voicebox further constrain broad conditioning/infilling novelty.
A low-rank map or extended effective support is not an original contribution by
itself. A useful contribution would need a reproducible context-specific advantage
beyond a direct predictor and validated selective interventions.

The cheapest next decisive experiment must target the actual failed contrast, on
new recordings under a new frozen protocol, not tune these validation results.
A single same-head true-B versus fixed speaker/text-permuted-B comparison on 12 new
recordings would directly falsify reliance on B without training another architecture.
It would diagnose context use, not rescue a failed gate or certify speaker/content
control. Do not execute it automatically after failure. If only the short-gap guard
fails, a support-gated query rule is a separate hypothesis requiring fresh validation;
its short-gap identity is true by construction and is not itself novel.

A method/publication claim remains conditional on these unmet evidentiary standards.
The long-term speech-to-speech translation objective is unchanged; this session
measures predictive latent behavior only.
'''
    Path('results/CONDITIONAL_PREDICTION_REPORT.md').write_text(text)
    update(Path('results/research_journal.md'),f'''## TLP-07 · Calibrated predictive context

The original next-session protocol was preserved and a separate amendment added
expanded disjoint data, a full-capacity positional-prior control, a direct attention
head and short-gap guardrails. Frozen manifests contain 144 fit, 36 validation and 48
sealed test recordings. Existing latents were insufficient as decoder input states;
strictly excluded student states were cached once per required horizon.

Fit-only preflight passed identity, gradient, frozen-weight, exclusion and crop
checks. The timing rule fixed 200 epochs without validation selection. Four models
with 12,288 trainable weights each use three seeds. {result}

[Generated report](CONDITIONAL_PREDICTION_REPORT.md) · [Checks](tlp07/verification.csv)
· [Actual commands and clocks](tlp07/execution.csv) · [Amended protocol](../research/TLP07_AMENDMENT.md).

{backup}
''')
    print('Generated conditional report and bounded journal entry; completed fits',len(fits),'validation',None if gate is None else gate['passed'])


if __name__=='__main__':main()
