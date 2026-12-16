"""A10 and A12: accent from a phone recogniser, and a WER that hears accent, from saved audio.

Reads results/<stem>_audio/manifest.csv, written by e2_maps (save_audio). No map is run again:
these are measures of the audio that E2 scored.

  accent_phones  cosine of the confusion profile of a set of clips (how each canonical phone was
                 realised, by a phone recogniser) to that of the target accent in L2-ARCTIC's manual
                 annotation of the fold's fitting speakers, both relative to the mean over the L2
                 accents. L2 targets only: the native speakers have no annotation.   (A10, claim C3b)
  wer_native     word error rate of a recogniser trained on LibriSpeech only            (A12)
  unknown        share of recogniser tokens with no ARPAbet phone (a check on the IPA map)

and the A10 validity gate: on the natural test utterances of every fold's held-out L2 speakers,
does the nearest annotation profile name the speaker's own accent? -> results/a10_gate.csv. Its
result goes into the decisions log before the E2-test rows of this file are read.

Rows: results/<stem>_rescore.csv, keyed like e2_maps.csv; identity once per target, and the
unvocoded recordings as system "original". Finished rows are skipped, so a run can be resumed.

    python -m experiments.rescore [--set tag=...]
"""
import csv
from collections import defaultdict

import numpy as np

from experiments.common import load_frames, load_table, read_csv, setup, write_csv, write_meta
from otaccent import corpus, metrics

FIELDS = ["fold", "source", "speaker", "target", "system", "strength", "accent_phones", "wer_native", "unknown", "clips"]


def references(l2_root, tab, held, p, ref_speakers=None) -> dict:
    """L2 accent -> confusion profile of the annotated utterances of its fitting speakers in a fold."""
    K = len(corpus.PHONES)
    refs = {}
    for a in np.unique(tab.accents):
        if a not in corpus.L2_ARCTIC:
            continue
        C = np.zeros((K, K + 1))
        for i in tab.idx(a, exclude=held)[:ref_speakers]:
            for path in corpus.annotations(l2_root, tab.speakers[i]):
                C += metrics.confusion_counts(metrics.annotation_pairs(corpus.annotated_phones(path)))
        if C.sum():
            refs[a] = metrics.confusion_profile(C, p)[0]
    return refs


def recognise(rec, wavs, canonical) -> tuple[np.ndarray, float]:
    """Summed confusion counts of a set of clips against their canonical phones; share of unknown tokens."""
    K = len(corpus.PHONES)
    C, unknown, total = np.zeros((K, K + 1)), 0, 0
    for wav, canon in zip(wavs, canonical):
        ids, u = rec(wav)
        C += metrics.confusion_counts(metrics.align_phones(canon, ids))
        unknown, total = unknown + u, total + len(ids) + u
    return C, unknown / max(total, 1)


def scores(C, refs, p) -> tuple[list, np.ndarray]:
    """Accent names and the cosine of a confusion profile to each reference (metrics.accent_scores)."""
    names = sorted(refs)
    prof, present = metrics.confusion_profile(C, p)
    return names, metrics.accent_scores(prof, present, np.stack([refs[a] for a in names]), p)


def main():
    cfg = setup(__doc__)
    assert not cfg.synthetic, "rescore reads the saved audio of a real run"
    import soundfile as sf
    stem = "e2_maps" + (f"_{cfg.tag}" if cfg.tag else "")
    audio = cfg.results / f"{stem}_audio"
    tab = load_table(cfg, cfg.edit_layer)
    p, names = tab.content(), np.unique(tab.accents)
    rec = metrics.PhoneRecognizer(cfg.device, cfg.phone_recognizer)
    asr = metrics.NativeAsr(cfg.device, cfg.asr_native)
    n_folds = min(len(tab.idx(a)) for a in names)
    held = {f: list(tab.speakers[[tab.idx(a)[f] for a in names]]) for f in range(n_folds)}
    refs = {f: references(cfg.l2_arctic, tab, held[f], p, cfg.ref_speakers) for f in range(n_folds)}
    test = {}                                                  # speaker -> utt id -> (canonical, text, wav)
    for s in tab.speakers:
        f = load_frames(cfg, s)
        test[str(s)] = {str(f.ids[u]): (metrics.canonical_phones(f.labels[f.utt == u]), str(f.texts[u]), f.wavs[u])
                        for u in np.flatnonzero(f.is_test)}

    # A10 validity gate: natural speech of every held-out L2 speaker, every fold
    gate = []
    for fold in range(n_folds):
        for a, spk in zip(names, held[fold]):
            if a not in refs[fold]:
                continue
            t = test[str(spk)]
            C, unknown = recognise(rec, [w for _, _, w in t.values()], [c for c, _, _ in t.values()])
            keys, sc = scores(C, refs[fold], p)
            own = keys.index(a)
            gate.append(dict(fold=fold, speaker=spk, accent=a, hit=float(sc.argmax() == own),
                             margin=metrics.accent_margin(sc, own), unknown=unknown))
    write_csv(cfg.results / "a10_gate.csv", gate)
    print(f"A10 gate: own accent named in {np.mean([g['hit'] for g in gate]):.3f} of {len(gate)} speakers "
          f"(chance {1 / max(1, len(refs[0])):.3f}); the interval comes from paper_assets")

    # the saved audio of E2
    groups = defaultdict(list)
    for r in csv.DictReader(open(audio / "manifest.csv")):
        groups[(int(r["fold"]), r["source"], r["speaker"], r["target"], r["system"], float(r["strength"]))].append(r)
    out_path = cfg.results / f"{stem}_rescore.csv"
    done = {(int(r["fold"]), r["source"], r["target"], r["system"], float(r["strength"])) for r in read_csv(out_path)}
    if not done:
        csv.writer(open(out_path, "w", newline="")).writerow(FIELDS)
    targets = defaultdict(set)
    for fold, source, spk, target, system, a in groups:
        if system != "identity":
            targets[(fold, spk)].add(target)

    def measure(clips, spk):
        t = test[spk]
        wavs = [sf.read(audio / c["path"], dtype="float32")[0] for c in clips]
        C, unknown = recognise(rec, wavs, [t[c["utt"]][0] for c in clips])
        texts = [t[c["utt"]][1] for c in clips]
        return C, unknown, asr.wer(texts, [asr(w) for w in wavs])

    def write(fold, source, spk, target, system, a, C, unknown, wer, n):
        if (fold, source, target, system, a) in done:
            return
        acc = np.nan
        if target in refs[fold]:
            keys, sc = scores(C, refs[fold], p)
            acc = float(sc[keys.index(target)])
        csv.writer(open(out_path, "a", newline="")).writerow([fold, source, spk, target, system, a, acc, wer, unknown, n])

    for (fold, source, spk, target, system, a), clips in sorted(groups.items()):
        if system == "identity":                                # once, scored against every target it was edited towards
            if all((fold, source, t, "identity", 0.0) in done for t in targets[(fold, spk)]):
                continue
            C, unknown, wer = measure(clips, spk)
            for t in sorted(targets[(fold, spk)]):
                write(fold, source, spk, t, "identity", 0.0, C, unknown, wer, len(clips))
            t = test[spk]                                       # the unvocoded recordings, for E0's line of A12
            Co, uo = recognise(rec, [w for _, _, w in t.values()], [c for c, _, _ in t.values()])
            wo = asr.wer([x for _, x, _ in t.values()], [asr(w) for _, _, w in t.values()])
            for tg in sorted(targets[(fold, spk)]):
                write(fold, source, spk, tg, "original", 0.0, Co, uo, wo, len(t))
        elif (fold, source, target, system, a) not in done:
            write(fold, source, spk, target, system, a, *measure(clips, spk), len(clips))
        print(f"fold {fold}: {spk} {system} -> {target} at {a:g}")
    write_meta(cfg, f"{stem}_rescore")


if __name__ == "__main__":
    main()
