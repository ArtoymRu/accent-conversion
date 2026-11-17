"""E0. The channel gate: is WavLM -> HiFi-GAN resynthesis clean before anything is edited?

Compares the original test utterances with their resynthesis by both public
vocoders, for one speaker per accent (fold 0, so the test folds stay untouched).

Words and voice: WER, Resemblyzer and ECAPA cosine to the original.

Accent retention: the vocoder was trained on native read speech and may pull
frames towards it. Every accent claim downstream is made after resynthesis, so
the channel must first keep the accent that is already there. For each
speaker, the phone profile of the test utterances is scored against the
training profiles of the *other* speakers of every accent (leave one speaker
out), once on the frames of the original audio and once on the frames
re-encoded from the resynthesis. Reported: whether the own accent is the best
match (hit) and by how much (margin: own score minus the mean of the others).
Retention is the ratio of mean margins, resynthesis / original.

Pass if WER and the speaker cosines stay close to the original, retention is at
least the threshold in the journal, and the files in results/e0_audio do not
sound robotic. If this fails, no audio claim downstream means anything.

    python -m experiments.e0_channel
"""
import numpy as np
import soundfile as sf

from experiments.common import load_frames, load_table, setup, show, write_csv, write_meta
from otaccent import features, metrics
from otaccent.stats import profiles


def main():
    cfg = setup(__doc__)
    assert not cfg.synthetic, "E0 is about audio; it has no synthetic version"
    tab = load_table(cfg, cfg.edit_layer)
    p, names = tab.content(), list(np.unique(tab.accents))
    pro = profiles(tab.means(), p)
    fold = cfg.dev_folds[0]
    speakers = [tab.speakers[tab.idx(a)[fold]] for a in names]                  # one per accent, fold 0
    vocoders = {"resynthesis (prematched vocoder)": features.Vocoder(cfg.device, prematched=True),
                "resynthesis (plain vocoder)": features.Vocoder(cfg.device, prematched=False)}
    encoder = features.Encoder(cfg.device)
    asr = metrics.Asr(cfg.device, cfg.whisper)
    voices = {"secs": metrics.Resemblyzer(cfg.device), "ecapa": metrics.Ecapa(cfg.device)}
    audio = cfg.results / "e0_audio"
    audio.mkdir(exist_ok=True)

    refs, hyps, cos = [], {"original": []}, {k: {} for k in voices}
    accent_rows = []
    for spk in speakers:
        f = load_frames(cfg, spk)
        own = names.index(str(tab.accents[list(tab.speakers).index(spk)]))
        loso = np.stack([pro[tab.idx(a, exclude=(spk,))].mean(0) for a in names])  # never the speaker itself
        test = np.flatnonzero(f.is_test)
        frames = {"original": ([f.frames[f.utt == u] for u in test], [f.labels[f.utt == u] for u in test])}
        for u in test:
            refs.append(str(f.texts[u]))
            hyps["original"].append(asr(f.wavs[u]))
            for name, vocoder in vocoders.items():
                out = vocoder(f.frames[f.utt == u])
                hyps.setdefault(name, []).append(asr(out))
                Z = encoder(out, (cfg.edit_layer,))[cfg.edit_layer]
                n = min(len(Z), int((f.utt == u).sum()))
                frames.setdefault(name, ([], []))
                frames[name][0].append(Z[:n]), frames[name][1].append(f.labels[f.utt == u][:n])
                for k, enc in voices.items():
                    cos[k].setdefault(name, []).append(float(enc(out) @ enc(f.wavs[u])))
                if u == test[0]:
                    sf.write(audio / f"{spk}_{name.split('(')[1][:-1].replace(' ', '_')}.wav", out, features.SR)
            if u == test[0]:
                sf.write(audio / f"{spk}_original.wav", f.wavs[u], features.SR)
        for name, (Xs, cs) in frames.items():
            prof, present = metrics.profile(np.concatenate(Xs), np.concatenate(cs), p)
            scores = metrics.accent_scores(prof, present, loso, p)
            accent_rows.append(dict(speaker=spk, accent=names[own], system=name, hit=float(scores.argmax() == own),
                                    margin=metrics.accent_margin(scores, own)))

    margin = lambda name: float(np.mean([r["margin"] for r in accent_rows if r["system"] == name]))
    rows = [dict(system=name, wer=asr.wer(refs, h),
                 **{k: float(np.mean(cos[k].get(name, [1.0]))) for k in voices},
                 accent_hit=float(np.mean([r["hit"] for r in accent_rows if r["system"] == name])),
                 accent_margin=margin(name), accent_retention=margin(name) / margin("original"))
            for name, h in hyps.items()]
    show(rows, ["system", "wer"] + list(voices) + ["accent_hit", "accent_margin", "accent_retention"])
    write_csv(cfg.results / "e0_channel.csv", rows)
    write_csv(cfg.results / "e0_accent.csv", accent_rows)
    write_meta(cfg, "e0_channel")
    print(f"listen: {audio}")


if __name__ == "__main__":
    main()
