"""T6, step 1: lay out both corpora as one Montreal Forced Aligner input. No GPU.

Writes <out>/<SPEAKER>/<utt>.wav and <utt>.lab (the transcript) for every
L2-ARCTIC speaker, the CMU ARCTIC native speakers and `ksp` (for M2). Audio is
linked, not copied, unless --copy (use --copy on a file system without links,
such as a mounted Google Drive).

    python -m experiments.prepare_mfa --out data/mfa_in [--copy]

Then, in an environment with MFA (Colab: `pip install -q condacolab`, then
`import condacolab; condacolab.install()`, then
`conda install -y -c conda-forge montreal-forced-aligner`):

    mfa model download acoustic english_us_arpa
    mfa model download dictionary english_us_arpa
    mfa align data/mfa_in english_us_arpa english_us_arpa data/mfa_out --clean -j 4

and set `alignments: data/mfa_out` in config.yaml. Words outside the
dictionary are listed by MFA; log their count in the journal (S0).
"""
import argparse
import shutil
from pathlib import Path

import yaml

from otaccent import corpus

M2_SPEAKERS = ["ksp"]           # Indian English, recorded with the CMU native speakers (journal A8)


def sources(l2_root, cmu_root):
    """(speaker, wav path, transcript) for every utterance with audio and a transcript."""
    for accent, speakers in corpus.L2_ARCTIC.items():
        for spk in speakers:
            d = Path(l2_root) / spk
            if not d.exists():
                d = Path(l2_root) / accent / spk
            for wav in sorted((d / "wav").glob("*.wav")):
                txt = d / "transcript" / f"{wav.stem}.txt"
                if txt.exists():
                    yield spk, wav, txt.read_text().strip()
    if cmu_root:
        for spk in corpus.CMU_ARCTIC["native"] + M2_SPEAKERS:
            d = Path(cmu_root) / f"cmu_us_{spk}_arctic"
            prompts = d / "etc" / "txt.done.data"
            if not prompts.exists():
                continue
            text = corpus._festvox_prompts(prompts)
            for wav in sorted((d / "wav").glob("*.wav")):
                if wav.stem in text:
                    yield spk, wav, text[wav.stem]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="data/mfa_in")
    ap.add_argument("--copy", action="store_true", help="copy audio instead of linking it")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out, counts = Path(args.out), {}
    for spk, wav, text in sources(cfg["l2_arctic"], cfg["cmu_arctic"]):
        d = out / spk
        d.mkdir(parents=True, exist_ok=True)
        target = d / wav.name
        if not target.exists():
            shutil.copy(wav, target) if args.copy else target.symlink_to(wav.resolve())
        (d / f"{wav.stem}.lab").write_text(text + "\n")
        counts[spk] = counts.get(spk, 0) + 1
    expected = [s for v in corpus.L2_ARCTIC.values() for s in v] + \
               (corpus.CMU_ARCTIC["native"] + M2_SPEAKERS if cfg["cmu_arctic"] else [])
    for spk in expected:
        print(f"{spk:6s} {counts.get(spk, 0):5d} utterances")
    missing = [s for s in expected if s not in counts]
    print(f"{len(counts)} of {len(expected)} speakers written to {out}; missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
