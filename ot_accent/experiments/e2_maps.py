"""E2, with the placebo of E3 and the strength sweep of E6. Every map, on held-out speakers.

Fold f holds out the f-th speaker of every accent. For each (source, target)
accent pair, the test utterances of the held-out source speaker are edited
towards the target accent by maps fitted on the remaining speakers, vocoded,
encoded again, and scored:

  accent        cosine of the edited speaker's phone profile to the profile of the HELD-OUT speaker
                of the target accent, who took no part in fitting the map
  accent_hit    1 if the target is the nearest of the other accents (held-out references)
  position      coordinate on the line from the source speaker's own profile (training utterances)
                to the held-out target speaker's profile: 0 = as before, 1 = the target speaker,
                < 0 = moved away from the target (own accent exaggerated when the target is native).
                The line also joins two people, so it does not reach 1 by accent alone; read changes
  accent_fit    the same cosine against the speakers the map was fitted on: circular for the
                maps fitted on them, kept as a diagnostic only
  centre_shift  how far the voice centre moved, in units of the typical distance between speakers
  profile_kept  cosine between the speaker's personal phone profile after and before the edit
  secs, ecapa   speaker cosine to the original recording (Resemblyzer, ECAPA)   (audio_metrics)
  wer, cer      Whisper word and character error rate                            (audio_metrics)
  stoi          intelligibility against the original recording                   (audio_metrics)
  effort        mean squared displacement of the edited frames

Hypotheses: conditional maps beat global ones on accent for held-out
speakers; translations beat barycentres on identity at equal accent; the
placebo moves accent by nothing.

    python -m experiments.e2_maps --folds dev      # tuning
    python -m experiments.e2_maps --folds test     # the numbers of the paper, once

With --synthetic there is no audio: edited frames are scored directly.
Finished rows are appended to results/e2_maps.csv, so a run can be resumed.

With save_audio (config), every scored clip is kept as FLAC under results/e2_maps_audio/fold<f>/
with a manifest (AudioStore), so that listening stimuli (E8) and metrics fixed after the run are
computed from the very audio that was scored, without running the maps again.
"""
import csv
from pathlib import Path

import numpy as np

from experiments.common import (accent_pairs, load_frames, load_table, read_csv, setup, show, style, write_csv,
                                write_meta)
from otaccent import corpus, maps, metrics, pace
from otaccent.stats import centres, conditional_delta, global_delta, moments, profiles

COLUMNS = ["fold", "source", "target", "system", "strength", "accent", "accent_hit", "accent_fit", "position",
           "centre_shift", "profile_kept", "secs", "ecapa", "wer", "cer", "stoi", "effort"]
NO_NEGATIVE = ("PACE-like",)    # systems whose strength has no meaning below zero
PACE_FIT_FRAMES = 3000          # frames per speaker used to fit the PACE-like subspace


def clip_name(system):
    """A system name as a directory name: 'conditional + global shift' -> 'conditional_plus_global_shift'."""
    return system.replace(" + ", "_plus_").replace(", ", "_").replace(" ", "_")


class AudioStore:
    """Every scored clip as 16-bit FLAC, and a manifest with one row per clip.

        <root>/fold<f>/<speaker>/identity/<utt>.flac                          resynthesis, once per source
        <root>/fold<f>/<speaker>/<target>/<system>/s<strength>/<utt>.flac      an edit
        <root>/manifest.csv

    <speaker> is the held-out source speaker, <utt> the corpus utterance id. Saving the same clip
    again (a resumed run) overwrites the file and adds no manifest row.
    """
    FIELDS = ["fold", "source", "speaker", "target", "system", "strength", "utt", "text", "path"]

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "manifest.csv"
        if not self.manifest.exists():
            csv.writer(open(self.manifest, "w", newline="")).writerow(self.FIELDS)

    def path(self, fold, speaker, target, system, strength, utt):
        d = self.root / f"fold{fold}" / speaker
        d = d / "identity" if system == "identity" else d / target / clip_name(system) / f"s{float(strength):g}"
        return d / f"{utt}.flac"

    def save(self, fold, source, speaker, target, system, strength, utts, texts, wavs, sr):
        import soundfile as sf
        with open(self.manifest, "a", newline="") as fh:
            out = csv.writer(fh)
            for utt, text, wav in zip(utts, texts, wavs):
                path = self.path(fold, speaker, target, system, strength, utt)
                new = not path.exists()
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, np.clip(np.asarray(wav, dtype=np.float32), -1, 1), sr, format="FLAC", subtype="PCM_16")
                if new:
                    out.writerow([fold, source, speaker, "" if system == "identity" else target, system,
                                  0.0 if system == "identity" else float(strength), utt, text,
                                  path.relative_to(self.root).as_posix()])


def placebo_pair(src, strata=None):
    """Fitting speakers of the source accent that the placebo compares: whatever its map does is
    speaker leak. With sexes known, the first two of the same sex, one against the other (journal
    A9), so that the placebo carries no sex x phone term; otherwise the first against the rest (A3)."""
    if strata is not None:
        for g in np.unique(np.asarray(strata)[src]):
            same = [i for i in src if strata[i] == g]
            if len(same) >= 2:
                return same[:1], same[1:2]
    return list(src[:1]), list(src[1:])


def build_systems(tab, p, s, src, tgt, pool, k, subspace, bank, strata=None):
    """name -> editor(X, c, strength). All maps are fitted on speakers `src` and `tgt` only."""
    m = tab.means()
    cen = centres(m, p)
    Delta, delta = conditional_delta(m, p, src, tgt), global_delta(m, p, src, tgt)
    one, rest = placebo_pair(src, strata)
    placebo = conditional_delta(m, p, rest, one) if len(src) > 1 and rest else None
    # the same placebo rescaled to the transport effort of Delta: 1-vs-1 (or 2-vs-1) is noisier than 3-vs-3,
    # so the raw placebo leaks more voice than the shift it controls for (Proposition 1)
    effort = lambda D: float(p @ (D ** 2).sum(1))
    matched = placebo * np.sqrt(effort(Delta) / effort(placebo)) \
        if placebo is not None and effort(Delta) > 0 and effort(placebo) > 0 else None
    whole = dict(centred=False, conditional=False)
    g_src, g_tgt = moments(tab, src, p, **whole), moments(tab, tgt, p, **whole)
    c_src, c_tgt = moments(tab, src, p), moments(tab, tgt, p)
    pool_X, pool_c, pool_centred = pool
    shifts = {}                                                # one transport problem per utterance and target

    def pace_edit(X, alpha, gamma):
        key = (X.shape, float(X[0, 0]), float(X[-1, -1]))
        if key not in shifts:
            shifts[key] = pace.stage1_shift(X, bank, subspace)
        return pace.edit(X, bank, subspace, alpha, gamma, k, shift=shifts[key])
    systems = {
        "placebo": lambda X, c, a: maps.shift(X, c, placebo, lam=a),
        "placebo, matched": lambda X, c, a: maps.shift(X, c, matched, lam=a),
        "global shift": lambda X, c, a: maps.shift(X, c, delta=delta, kappa=a),
        "conditional shift": lambda X, c, a: maps.shift(X, c, Delta, lam=a),
        "conditional + global shift": lambda X, c, a: maps.shift(X, c, Delta, delta, lam=a, kappa=a),
        "global affine": lambda X, c, a: maps.affine(X, c, g_src, g_tgt, lam=a),
        "conditional affine": lambda X, c, a: maps.affine(X, c, c_src, c_tgt, centre=cen[s], lam=a),
        "global barycentre": lambda X, c, a: maps.barycentre(X, c, pool_X, pool_c, k, a, conditional=False),
        "conditional barycentre": lambda X, c, a: maps.barycentre(X, c, pool_X, pool_c, k, a),
        "conditional barycentre, centred":
            lambda X, c, a: maps.barycentre(X - cen[s], c, pool_centred, pool_c, k, a) + cen[s],
        # our reimplementation of PACE from the paper (see otaccent/pace.py for what we had to assume)
        "PACE-like, stage 1": lambda X, c, a: pace_edit(X, a, 0.0),
        "PACE-like": lambda X, c, a: pace_edit(X, 1.0, min(1.0, 0.7 * a)),
    }
    if placebo is None:
        del systems["placebo"]
    if matched is None:
        del systems["placebo, matched"]
    return systems


def main():
    cfg = setup(__doc__)
    tab = load_table(cfg, cfg.edit_layer)
    p, m = tab.content(), tab.means()
    cen, names = centres(m, p), np.unique(tab.accents)
    strata = corpus.sexes(tab.speakers)                                    # None on the synthetic world
    pairs = accent_pairs(cfg, names)
    speaker_scale = np.sqrt(np.mean([np.sum((cen[i] - cen[j]) ** 2)
                                     for i in range(len(cen)) for j in range(i)]))
    frames = {s: load_frames(cfg, s) for s in tab.speakers}
    real = not cfg.synthetic
    audio = real and cfg.audio_metrics
    if real:
        import soundfile as sf
        from otaccent import features
        vocoder = features.Vocoder(cfg.device, cfg.prematched_vocoder)
        encoder = features.Encoder(cfg.device)
    stem = "e2_maps" + (f"_{cfg.tag}" if cfg.tag else "")
    store = AudioStore(cfg.results / f"{stem}_audio") if real and getattr(cfg, "save_audio", True) else None
    if audio:
        asr = metrics.Asr(cfg.device, cfg.whisper)
        voices = {"secs": metrics.Resemblyzer(cfg.device), "ecapa": metrics.Ecapa(cfg.device)}

    def channel(Y):
        """Edited frames -> waveform -> frames again. Without audio the channel is the identity."""
        if not real:
            return None, Y
        wav = vocoder(Y)
        return wav, encoder(wav, (cfg.edit_layer,))[cfg.edit_layer]

    out_path = cfg.results / f"{stem}.csv"
    done = {(r["fold"], r["source"], r["target"], r["system"], r["strength"]) for r in read_csv(out_path)}
    if not done:
        csv.writer(open(out_path, "w", newline="")).writerow(COLUMNS)
    n_folds = min(len(tab.idx(a)) for a in names)
    rng = np.random.default_rng(cfg.seed)
    speech = lambda q: ~q.is_test[q.utt]                                   # frames of the pool utterances
    for fold in (range(n_folds) if cfg.folds is None else cfg.folds):
        held_idx = [tab.idx(a)[fold] for a in names]                       # one speaker per accent
        held = list(tab.speakers[held_idx])
        assert strata is None or len(set(strata[held_idx])) == 1, f"fold {fold} mixes sexes: {held} (A9)"
        fit = lambda a: tab.idx(a, exclude=held)[:cfg.ref_speakers]        # the speakers a map may use
        refs_fit = np.stack([profiles(m, p)[fit(a)].mean(0) for a in names])
        refs_held = profiles(m, p)[held_idx]                               # never seen by any map
        # PACE-like subspace: frame-level PLS against accent labels, on the fitting speakers only
        sample = [(q.frames[speech(q)], a) for a in names for q in (frames[tab.speakers[i]] for i in fit(a))]
        sample = [(X[rng.choice(len(X), min(len(X), PACE_FIT_FRAMES), replace=False)], a) for X, a in sample]
        subspace = pace.fit_subspace(np.concatenate([X for X, _ in sample]),
                                     np.concatenate([np.full(len(X), a) for X, a in sample]), cfg.pace_dim)
        for source in sorted({a for a, _ in pairs}):
            s = tab.idx(source)[fold]
            f = frames[tab.speakers[s]]
            utts = [(f.frames[f.utt == u], f.labels[f.utt == u], u) for u in np.flatnonzero(f.is_test)]
            identity = [channel(X) for X, _, _ in utts]
            speaker = str(tab.speakers[s])
            ids, texts = [str(f.ids[u]) for _, _, u in utts], [str(f.texts[u]) for _, _, u in utts]
            if store:
                store.save(fold, source, speaker, None, "identity", 0.0, ids, texts,
                           [w for w, _ in identity], features.SR)
            original = {k: [enc(f.wavs[u]) for _, _, u in utts] for k, enc in voices.items()} if audio else {}

            def gather(outputs):
                Z = np.concatenate([z[:len(c)] for (_, z), (_, c, _) in zip(outputs, utts)])
                lab = np.concatenate([c[:len(z)] for (_, z), (_, c, _) in zip(outputs, utts)])
                return Z, lab

            def score(outputs, target):
                Z, lab = gather(outputs)
                Z0, lab0 = gather(identity)
                prof, present = metrics.profile(Z, lab, p)
                scores = metrics.accent_scores(prof, present, refs_held, p)
                t, a0 = list(names).index(target), list(names).index(source)
                others = [i for i in range(len(names)) if i != a0]
                row = dict(accent=scores[t], accent_fit=metrics.accent_scores(prof, present, refs_fit, p)[t],
                           position=metrics.axis_position(prof, present, refs_held[a0], refs_held[t], p) if t != a0 else np.nan,
                           accent_hit=float(others[int(scores[others].argmax())] == t) if t != a0 else np.nan,
                           secs=np.nan, ecapa=np.nan, wer=np.nan, cer=np.nan, stoi=np.nan)
                row["centre_shift"] = np.linalg.norm(metrics.centre(Z, lab, p) - metrics.centre(Z0, lab0, p)) / speaker_scale
                row["profile_kept"] = metrics.profile_kept(prof, metrics.profile(Z0, lab0, p)[0], present, refs_fit, p)
                if audio:
                    for k, enc in voices.items():
                        row[k] = float(np.mean([enc(w) @ e for (w, _), e in zip(outputs, original[k])]))
                    texts, hyps = [str(f.texts[u]) for _, _, u in utts], [asr(w) for w, _ in outputs]
                    row["wer"], row["cer"] = asr.wer(texts, hyps), asr.cer(texts, hyps)
                    row["stoi"] = float(np.mean([metrics.stoi(f.wavs[u], w) for (w, _), (_, _, u) in zip(outputs, utts)]))
                return row

            for target in [b for a, b in pairs if a == source]:
                src, tgt = fit(source), fit(target)
                pf = [frames[tab.speakers[t]] for t in tgt]
                pool = (np.concatenate([q.frames[speech(q)] for q in pf]),
                        np.concatenate([q.labels[speech(q)] for q in pf]),
                        np.concatenate([q.frames[speech(q)] - cen[t] for q, t in zip(pf, tgt)]))
                bank = pool[0][rng.choice(len(pool[0]), min(len(pool[0]), cfg.pace_bank), replace=False)]
                systems = build_systems(tab, p, s, src, tgt, pool, cfg.knn, subspace, bank, strata)
                chosen = [n for n in systems if cfg.systems is None or n in cfg.systems]
                runs = [("identity", 0.0, lambda X, c, a: X)] + \
                       [(name, a, systems[name]) for name in chosen for a in cfg.strengths
                        if a >= 0 or not name.startswith(NO_NEGATIVE)]
                for name, a, fn in runs:
                    if (float(fold), source, target, name, a) in done:
                        continue
                    edited = [fn(X, c, a) for X, c, _ in utts]
                    outputs = identity if name == "identity" else [channel(Y) for Y in edited]
                    if store and name != "identity":        # before the row: a row in the csv means its audio exists
                        store.save(fold, source, speaker, target, name, a, ids, texts,
                                   [w for w, _ in outputs], features.SR)
                    effort = np.mean(np.concatenate([((Y - X) ** 2).sum(1)[c >= 0] for Y, (X, c, _) in zip(edited, utts)]))
                    row = dict(fold=fold, source=source, target=target, system=name, strength=a,
                               effort=effort, **score(outputs, target))
                    csv.writer(open(out_path, "a", newline="")).writerow([row[k] for k in COLUMNS])
                    if real and fold == 0 and a in (0.0, 1.0):
                        d = cfg.results / f"{stem}_audio" / f"{source}_to_{target}"
                        d.mkdir(parents=True, exist_ok=True)
                        sf.write(d / f"{name.replace(' ', '_').replace(',', '')}.wav", outputs[0][0], features.SR)
                print(f"fold {fold}: {source} -> {target} done")
    write_meta(cfg, stem)
    report(cfg, read_csv(out_path), stem)


def report(cfg, rows, stem="e2_maps"):
    """Summary at strength 1 (differences to identity, mean and standard error over items) and the frontier."""
    base = {(r["fold"], r["source"], r["target"]): r for r in rows if r["system"] == "identity"}
    for r in rows:
        b = base[(r["fold"], r["source"], r["target"])]
        for k in ("accent", "position", "secs", "ecapa", "wer", "cer"):
            r["d_" + k] = r[k] - b[k]
    systems = list(dict.fromkeys(r["system"] for r in rows if r["system"] != "identity"))
    keys = ["d_accent", "d_position", "accent_hit", "centre_shift", "profile_kept", "d_secs", "d_ecapa", "d_wer", "d_cer",
            "stoi", "effort"]
    summary = []
    for name in systems:
        sel = [r for r in rows if r["system"] == name and r["strength"] == 1.0]
        if sel:
            row = dict(system=name, items=len(sel))
            for k in keys:
                v = np.array([r[k] for r in sel])
                row[k], row[k + "_sem"] = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
            summary.append(row)
    print("\nstrength 1, all folds present in the file, differences to identity resynthesis (standard errors in the csv)")
    show(summary, ["system", "items"] + keys)
    write_csv(cfg.results / f"{stem}_summary.csv", summary)

    audio = not np.isnan(rows[0]["secs"])
    ykey, ylabel = ("d_secs", "change in speaker cosine (Resemblyzer)") if audio else \
                   ("centre_shift", "shift of the voice centre (speaker distances)")
    mean = lambda sel, k: float(np.mean([r[k] for r in sel]))
    plt = style()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name in systems:
        strengths = sorted({r["strength"] for r in rows if r["system"] == name})
        pts = [[r for r in rows if r["system"] == name and r["strength"] == a] for a in strengths]
        ax.plot([mean(q, "d_accent") for q in pts], [mean(q, ykey) for q in pts], "o-", ms=3, lw=1, label=name)
    if not audio:
        ax.invert_yaxis()
    ax.set(xlabel="accent moved towards target (change in profile cosine)", ylabel=ylabel,
           title="Accent against identity; strength grows along each line")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(cfg.results / f"{stem}_frontier.pdf")
    print(f"wrote {cfg.results / f'{stem}_frontier.pdf'}")


if __name__ == "__main__":
    main()
