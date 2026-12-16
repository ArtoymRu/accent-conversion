"""S0. Audit of the corpus before anything is computed. No GPU, no audio decoding.

For every speaker: utterances found, utterances with an alignment, speech
frames per phone (from the alignments), total speech time; and for the corpus:
the sentences shared by all speakers and the ones that will be held out as
test utterances; where L2-ARCTIC's manual annotation exists, how many phones
the annotators marked as substituted, deleted or added. Writes
results/s0_speakers.csv and results/s0_phones.csv.

Pass if every speaker of every accent is present with alignments, the shared
sentence set is large, and no phone that matters is missing for any speaker.

    python -m experiments.s0_data
"""
from collections import defaultdict

import numpy as np

from experiments.common import setup, show, write_csv, write_meta
from otaccent import corpus
from otaccent.features import HOP_S


def main():
    cfg = setup(__doc__)
    assert not cfg.synthetic, "S0 audits the real corpus"
    by_speaker = defaultdict(list)
    for u in corpus.utterances(cfg.l2_arctic, cfg.cmu_arctic, cfg.alignments):
        by_speaker[u.speaker].append(u)
    groups = {**corpus.L2_ARCTIC, **(corpus.CMU_ARCTIC if cfg.cmu_arctic else {})}
    expected = [s for speakers in groups.values() for s in speakers]
    missing = [s for s in expected if s not in by_speaker]
    assert by_speaker, "no utterances found: check l2_arctic in the config and the layout in the README"
    shared = sorted(set.intersection(*(set(u.utt for u in us) for us in by_speaker.values())))
    speakers, phones = [], []
    for spk, utts in sorted(by_speaker.items()):
        seconds = np.zeros(len(corpus.PHONES))
        for u in utts:
            for start, end, ph in u.phones():
                if ph >= 0:
                    seconds[ph] += end - start
        kinds = defaultdict(int)                                   # manual annotation, if shipped
        annotated = [u.annotation() for u in utts if u.annotation().exists()]
        for path in annotated:
            for *_, kind in corpus.annotated_phones(path):
                kinds[kind] += 1
        marked = max(1, sum(v for k, v in kinds.items() if k != "silence"))
        speakers.append(dict(speaker=spk, accent=utts[0].accent, sex=corpus.SEX.get(spk, "?"),
                             fold=corpus.FOLD.get(spk, "-"), utterances=len(utts),
                             speech_minutes=float(seconds.sum() / 60),
                             phones_under_50_frames=int((seconds / HOP_S < 50).sum()),
                             annotated_utts=len(annotated),
                             **{f"annot_{k}": kinds[k] / marked for k in ("s", "d", "a")},
                             annot_other_tags=",".join(sorted(k for k in kinds if k not in ("ok", "silence", "s", "d", "a")))))
        phones += [dict(speaker=spk, accent=utts[0].accent, phone=corpus.PHONES[k], frames=int(seconds[k] / HOP_S))
                   for k in range(len(corpus.PHONES))]
    show(speakers, list(speakers[0]), "{:.1f}")
    print(f"\nspeakers found: {len(by_speaker)} of {len(expected)} expected; missing: {missing or 'none'}")
    print(f"sentences shared by all speakers: {len(shared)}")
    print("HUMAN (A9): check the sex column against the speaker table of the corpus README; "
          "a wrong entry in corpus.SEX makes a wrong fold")
    print(f"test sentences: {shared[-cfg.test_utts:]}")
    write_csv(cfg.results / "s0_speakers.csv", speakers)
    write_csv(cfg.results / "s0_phones.csv", phones)
    write_meta(cfg, "s0_data")


if __name__ == "__main__":
    main()
