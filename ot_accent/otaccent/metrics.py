"""What we measure.

Accent is measured where the paper says it lives: in the speaker-centred phone
profile. An utterance-level mean cannot see a conditional edit at all, because
sum_c p_c Delta_c = 0 by construction.
"""
import numpy as np

from .corpus import PHONES, phone_id
from .stats import centres, profiles


# ---- accent, from frames ------------------------------------------------------

def profile(X, c, p):
    """Speaker-centred phone means of a set of frames. Returns (K, d) and the phones present."""
    K = len(p)
    n = np.bincount(c[c >= 0], minlength=K)
    present = (n > 0) & (p > 0)
    means = np.zeros((K, X.shape[1]))
    np.add.at(means, c[c >= 0], X[c >= 0])
    means /= np.maximum(n, 1)[:, None]
    q = np.where(present, p, 0) / p[present].sum()
    return (means - q @ means) * present[:, None], present


def centre(X, c, p) -> np.ndarray:
    """Content-balanced centre of a set of frames: sum_c p_c mean_c, over the phones present."""
    n = np.bincount(c[c >= 0], minlength=len(p))
    present = (n > 0) & (p > 0)
    means = np.zeros((len(p), X.shape[1]))
    np.add.at(means, c[c >= 0], X[c >= 0])
    return (np.where(present, p, 0) / p[present].sum()) @ (means / np.maximum(n, 1)[:, None])


def accent_scores(prof, present, refs, p) -> np.ndarray:
    """Cosine between a profile and each reference accent profile, both taken
    relative to the mean reference (the part every accent shares is content)."""
    w = (np.sqrt(p) * present)[:, None]
    common = refs.mean(0)
    a = ((prof - common) * w).ravel()
    B = ((refs - common) * w).reshape(len(refs), -1)
    return B @ a / (np.linalg.norm(B, axis=1) * np.linalg.norm(a) + 1e-12)


def axis_position(prof, present, ref_from, ref_to, p) -> float:
    """Where a profile sits on the line from one reference profile to another.

    0 at ref_from, 1 at ref_to; the coordinate of the projection, p-weighted.
    It is the accent-strength read-out: for a speaker edited along own accent
    -> native, it falls from about 0 towards 1 as the accent is removed and
    goes below 0 when it is exaggerated. Only phones present enter.
    """
    w = (np.sqrt(p) * present)[:, None]
    a, b = ((prof - ref_from) * w).ravel(), ((ref_to - ref_from) * w).ravel()
    return float(a @ b / (b @ b + 1e-12))


def accent_margin(scores, own) -> float:
    """Score of the speaker's own accent minus the mean score of the others (accent_scores output)."""
    others = np.delete(scores, own)
    return float(scores[own] - others.mean())


def profile_kept(prof, prof0, present, refs, p) -> float:
    """How much of a speaker's personal way of saying each phone survived an edit.

    Both profiles are stripped of the accent subspace (the span of the reference
    accent profiles); what is left is the speaker's own term w_{s,c}. Returns
    the cosine between what is left after and before the edit: 1 for a
    translation along accent directions, low when the voice was replaced.
    """
    w = (np.sqrt(p) * present)[:, None]
    common = refs.mean(0)
    B = ((refs - common) * w).reshape(len(refs), -1)
    Q = np.linalg.qr(B.T)[0][:, :len(refs) - 1]                # refs - common has rank A - 1
    rest = lambda r: (lambda a: a - Q @ (Q.T @ a))(((r - common) * w).ravel())
    a, b = rest(prof), rest(prof0)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _group_offsets(x, groups, keep):
    """Mean of x over the kept speakers of each group, minus the mean over all kept speakers."""
    off = np.zeros_like(x)
    for g in np.unique(groups):
        off[groups == g] = x[keep & (groups == g)].mean(0) - x[keep].mean(0)
    return off


def loso_accent_id(tab, p=None, strata=None) -> dict:
    """Leave-one-speaker-out accent identification, from the profile and from the centre.

    The profile is the conditional view of a speaker, the centre the global one. With `strata`
    (sex), each stratum's mean profile and centre, computed without the left-out speaker, are taken
    out first (journal A9): otherwise the left-out speaker's own accent is the only one with fewer
    speakers of their sex, and sex x phone counts against the right answer.
    """
    p = tab.content() if p is None else p
    m, names = tab.means(), np.unique(tab.accents)
    cen0, pro0 = centres(m, p), profiles(m, p)
    hit = {"conditional": [], "global": []}
    for s in range(len(tab.speakers)):
        cen, pro = cen0, pro0
        if strata is not None:
            keep, groups = np.arange(len(tab.speakers)) != s, np.asarray(strata)
            cen, pro = cen0 - _group_offsets(cen0, groups, keep), pro0 - _group_offsets(pro0, groups, keep)
        others = [np.setdiff1d(tab.idx(a), [s]) for a in names]
        refs = np.stack([pro[i].mean(0) for i in others])
        hit["conditional"].append(names[accent_scores(pro[s], p > 0, refs, p).argmax()] == tab.accents[s])
        cref = np.stack([cen[i].mean(0) for i in others])
        a, B = cen[s] - cref.mean(0), cref - cref.mean(0)
        hit["global"].append(names[(B @ a / np.linalg.norm(B, axis=1)).argmax()] == tab.accents[s])
    return {k: float(np.mean(v)) for k, v in hit.items()}


# ---- accent, from a phone recogniser (journal A10) ---------------------------------
#
# Outside the edited space: a phone recogniser listens to the audio, its phone string is aligned to
# the canonical phones, and the pattern of substitutions and deletions per canonical phone (the
# confusion profile) is compared with the pattern that L2-ARCTIC's annotators heard from speakers
# of each first language. Same reading as `accent_scores`: cosine to the target accent's profile,
# both taken relative to the mean over accents, so what every accent (and the recogniser) shares
# cancels.

DELETION = len(PHONES)                     # column of a canonical phone that was not realised

# espeak IPA, as emitted by wav2vec 2.0 phone-CTC models, to the 39 ARPAbet phones of the alignments.
# Fixed with the recogniser in the decisions log before E2-test (A10). The flap goes to T, the
# commonest source of a flap in the prompts; unknown symbols are dropped and counted.
IPA = {
    "ɑ": "AA", "a": "AA", "ɒ": "AA", "æ": "AE", "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɔ": "AO",
    "aʊ": "AW", "aɪ": "AY", "ɛ": "EH", "e": "EH", "ɚ": "ER", "ɝ": "ER", "ɜ": "ER", "eɪ": "EY",
    "ɪ": "IH", "ᵻ": "IH", "i": "IY", "oʊ": "OW", "əʊ": "OW", "o": "OW", "ɔɪ": "OY", "ʊ": "UH", "u": "UW",
    "b": "B", "tʃ": "CH", "d": "D", "ð": "DH", "f": "F", "ɡ": "G", "g": "G", "h": "HH", "dʒ": "JH",
    "k": "K", "l": "L", "ɫ": "L", "m": "M", "n": "N", "ŋ": "NG", "p": "P", "ɹ": "R", "r": "R", "ɾ": "T",
    "s": "S", "ʃ": "SH", "t": "T", "θ": "TH", "v": "V", "w": "W", "ʍ": "W", "j": "Y", "z": "Z", "ʒ": "ZH",
}
_MARKS = str.maketrans("", "", "ːˑˈˌ\u0329\u032a\u0303ʰʲʷ̩̪̃")   # length, stress, syllabic, dental, nasal, release


def ipa_to_arpa(tokens) -> tuple[list[int], int]:
    """ARPAbet ids of recogniser tokens, and how many tokens had no ARPAbet phone.

    Two adjacent tokens that together form one phone (a diphthong or affricate the model emitted
    in two pieces, "a" "ɪ") are read as that phone.
    """
    base = [t.translate(_MARKS) for t in tokens]
    out, unknown, i = [], 0, 0
    while i < len(base):
        if i + 1 < len(base) and base[i] + base[i + 1] in IPA:
            out.append(PHONES.index(IPA[base[i] + base[i + 1]]))
            i += 2
            continue
        if base[i] in IPA:
            out.append(PHONES.index(IPA[base[i]]))
        elif base[i].strip():
            unknown += 1
        i += 1
    return out, unknown


def ctc_greedy(ids, blank) -> list[int]:
    """Greedy CTC decoding of frame-wise argmax ids: merge repeats, then drop blanks."""
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(int(i))
        prev = i
    return out


def canonical_phones(labels) -> list[int]:
    """The canonical phone string of an utterance from its frame labels: runs merged, silence dropped.

    Two identical phones across a word boundary merge into one; both strings are read the same way
    for every system, so the identity baseline absorbs it.
    """
    out = []
    for i, c in enumerate(labels):
        if c >= 0 and (i == 0 or labels[i - 1] != c):
            out.append(int(c))
    return out


def align_phones(canonical, recognised) -> list[tuple[int, int]]:
    """Edit-distance alignment: (canonical phone, realised phone or DELETION); insertions are dropped."""
    n, m = len(canonical), len(recognised)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (canonical[i - 1] != recognised[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    pairs, i, j = [], n, m
    while i > 0:
        if j > 0 and D[i, j] == D[i - 1, j - 1] + (canonical[i - 1] != recognised[j - 1]):
            pairs.append((canonical[i - 1], recognised[j - 1]))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            pairs.append((canonical[i - 1], DELETION))
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def confusion_counts(pairs, K=len(PHONES)) -> np.ndarray:
    """(K, K + 1) counts of how each canonical phone was realised; the last column is deletion."""
    C = np.zeros((K, K + 1))
    for c, r in pairs:
        C[c, r] += 1
    return C


def annotation_pairs(entries) -> list[tuple[int, int]]:
    """(canonical, perceived) pairs from `corpus.annotated_phones` entries, for the reference profiles.

    ok: realised as itself; s: the perceived phone (a distortion mark "*" is read as that phone);
    d: DELETION. Additions and silence have no canonical phone and are skipped, as insertions are
    skipped in `align_phones`; so is a perceived label outside the 39 phones.
    """
    out = []
    for *_, canonical, perceived, kind in entries:
        if canonical < 0:
            continue
        if kind == "ok":
            out.append((canonical, canonical))
        elif kind == "d":
            out.append((canonical, DELETION))
        elif kind == "s":
            ph = phone_id(perceived.replace("*", ""))
            if ph >= 0:
                out.append((canonical, ph))
    return out


def confusion_profile(counts, p, min_count=1):
    """Row-normalised confusion counts and the canonical phones present: the input of `accent_scores`.

    Each canonical phone's row is the distribution of its realisations; `accent_scores` weights rows
    by sqrt(p_c) as it weights phone means.
    """
    n = counts.sum(1)
    present = (n >= min_count) & (p > 0)
    return counts / np.maximum(n, 1)[:, None] * present[:, None], present


class PhoneRecognizer:
    """wav2vec 2.0 phone CTC (journal A10). rec(wav at 16 kHz) -> (ARPAbet ids, unknown token count).

    Decoded greedily from the checkpoint's own vocabulary file, so no phonemiser is needed.
    """

    def __init__(self, device="cuda", checkpoint="facebook/wav2vec2-xlsr-53-espeak-cv-ft"):
        import json
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch, self.device = torch, device
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(device).eval()
        vocab = json.load(open(hf_hub_download(checkpoint, "vocab.json")))
        self.tokens = {i: t for t, i in vocab.items()}
        self.blank = vocab.get("<pad>", 0)

    def logits_ids(self, wav) -> np.ndarray:
        w = np.asarray(wav, dtype=np.float32)
        w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)                      # the checkpoints' feature extractor
        with self.torch.inference_mode():
            x = self.torch.from_numpy(w)[None].to(self.device)
            return self.model(x).logits[0].argmax(-1).cpu().numpy()

    def __call__(self, wav):
        tokens = [self.tokens[i] for i in ctc_greedy(self.logits_ids(wav), self.blank)]
        return ipa_to_arpa([t for t in tokens if not (t.startswith("<") and t.endswith(">"))])


class NativeAsr(PhoneRecognizer):
    """A CTC recogniser trained on native read English only (journal A12): asr(wav) -> text.

    Its word error rate rises with foreign accent, where Whisper's barely moves. Scored with
    Whisper's English normaliser, as `Asr` is.
    """

    def __init__(self, device="cuda", checkpoint="facebook/wav2vec2-base-960h"):
        super().__init__(device, checkpoint)
        from whisper.normalizers import EnglishTextNormalizer
        self.norm = EnglishTextNormalizer()

    def __call__(self, wav) -> str:
        chars = [self.tokens[i] for i in ctc_greedy(self.logits_ids(wav), self.blank)]
        return "".join(" " if c == "|" else c for c in chars if not c.startswith("<")).strip().lower()

    def wer(self, refs, hyps) -> float:
        return Asr.wer(self, refs, hyps)

    def cer(self, refs, hyps) -> float:
        return Asr.cer(self, refs, hyps)


# ---- intelligibility and identity, from audio ---------------------------------

class Asr:
    """Whisper. asr(wav) -> text; Asr.wer(refs, hyps) with Whisper's English normaliser."""

    def __init__(self, device="cuda", name="base"):
        import whisper
        from whisper.normalizers import EnglishTextNormalizer
        self.model, self.norm = whisper.load_model(name, device=device), EnglishTextNormalizer()
        self.fp16 = device != "cpu"

    def __call__(self, wav) -> str:
        return self.model.transcribe(np.asarray(wav, dtype=np.float32), language="en", fp16=self.fp16)["text"]

    def wer(self, refs, hyps) -> float:
        import jiwer
        return jiwer.wer([self.norm(r) for r in refs], [self.norm(h) for h in hyps])

    def cer(self, refs, hyps) -> float:
        import jiwer
        return jiwer.cer([self.norm(r) for r in refs], [self.norm(h) for h in hyps])


def stoi(reference, processed, sr=16000) -> float:
    """Short-time objective intelligibility of `processed` against a time-aligned `reference`."""
    from pystoi import stoi as _stoi
    n = min(len(reference), len(processed))
    return float(_stoi(reference[:n], processed[:n], sr, extended=False))


class Resemblyzer:
    """GE2E d-vectors (the "SECS" of PACE). enc(wav at 16 kHz) -> unit vector."""

    def __init__(self, device="cuda"):
        from resemblyzer import VoiceEncoder
        self.model = VoiceEncoder(device=device, verbose=False)

    def __call__(self, wav) -> np.ndarray:
        from resemblyzer import preprocess_wav
        e = self.model.embed_utterance(preprocess_wav(np.asarray(wav, dtype=np.float32), source_sr=16000))
        return e / np.linalg.norm(e)


class Ecapa:
    """ECAPA-TDNN trained on VoxCeleb. enc(wav at 16 kHz) -> unit vector."""

    def __init__(self, device="cuda"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch = torch
        self.model = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                    run_opts={"device": device})

    def __call__(self, wav) -> np.ndarray:
        e = self.model.encode_batch(self.torch.from_numpy(np.asarray(wav, dtype=np.float32))[None])
        e = e.squeeze().cpu().numpy()
        return e / np.linalg.norm(e)
