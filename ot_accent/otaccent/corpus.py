"""Corpora: who speaks, with which accent, and which phone each instant should be.

Content is canonical: phones come from the transcript by forced alignment
(shipped with both corpora), never from clustering the frames.
"""
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG "
          "OW OY P R S SH T TH UH UW V W Y Z ZH").split()
PHONE_ID = {p: i for i, p in enumerate(PHONES)}
SILENCE = -1
_ALIASES = {"AX": "AH", "AXR": "ER", "IX": "IH"}

L2_ARCTIC = {
    "arabic": ["ABA", "SKA", "YBAA", "ZHAA"],
    "mandarin": ["BWC", "LXC", "NCC", "TXHC"],
    "hindi": ["ASI", "RRBI", "SVBI", "TNI"],
    "korean": ["HJK", "HKK", "YDCK", "YKWK"],
    "spanish": ["EBVS", "ERMS", "MBMPS", "NJS"],
    "vietnamese": ["HQTV", "PNV", "THV", "TLV"],
}
CMU_ARCTIC = {"native": ["bdl", "slt", "clb", "rms"]}


def phone_id(mark: str) -> int:
    """ARPAbet id of an alignment label; stress digits dropped; anything else is silence."""
    m = re.sub(r"\d", "", mark.strip().upper())
    return PHONE_ID.get(_ALIASES.get(m, m), SILENCE)


@dataclass(frozen=True)
class Utterance:
    speaker: str
    accent: str
    utt: str            # e.g. "arctic_a0001"; the same id is the same sentence for every speaker
    wav: Path
    align: Path

    def text(self) -> str:
        """Reference transcript."""
        prompts = self.wav.parents[1] / "etc" / "txt.done.data"          # CMU ARCTIC, whichever alignment
        if prompts.exists():
            return _festvox_prompts(prompts)[self.utt]
        return (self.wav.parents[1] / "transcript" / f"{self.utt}.txt").read_text().strip()

    def annotation(self) -> Path:
        """Manual phone annotation of L2-ARCTIC (a subset of utterances); may not exist."""
        return self.wav.parents[1] / "annotation" / f"{self.utt}.TextGrid"

    def phones(self) -> list[tuple[float, float, int]]:
        """[(start_s, end_s, phone_id)], silence included with id -1."""
        if self.align.suffix == ".lab":
            return _festvox_lab(self.align)
        return _textgrid(self.align)


def _textgrid(path: Path):
    import textgrid
    tiers = textgrid.TextGrid.fromFile(str(path)).tiers
    tier = next((t for t in tiers if t.name.lower().startswith("phone")), tiers[-1])
    return [(iv.minTime, iv.maxTime, phone_id(iv.mark)) for iv in tier]


def parse_annotated(mark: str):
    """One label of the L2-ARCTIC manual annotation: (canonical id, perceived label, kind).

    Correct phones carry a plain label ("AH0"). Errors carry "canonical,perceived,tag"
    with tag s (substitution), d (deletion: perceived is sil) or a (addition:
    canonical is sil). A "*" on the perceived phone marks a distortion; it is
    kept in the perceived label. Written from the corpus description, not from
    the files: S0 counts what it finds, and an unexpected tag is reported there.
    """
    parts = [q.strip() for q in mark.split(",")]
    if len(parts) == 1:
        ph = phone_id(parts[0])
        return ph, (PHONES[ph] if ph >= 0 else ""), ("ok" if ph >= 0 else "silence")
    canonical, perceived, tag = (parts + ["", ""])[:3]
    return phone_id(canonical), re.sub(r"\d", "", perceived.upper()), tag.lower() or "?"


def annotated_phones(path: Path) -> list[tuple[float, float, int, str, str]]:
    """[(start_s, end_s, canonical id, perceived label, kind)] of an annotation TextGrid."""
    import textgrid
    tiers = textgrid.TextGrid.fromFile(str(path)).tiers
    tier = next((t for t in tiers if t.name.lower().startswith("phone")), tiers[-1])
    return [(iv.minTime, iv.maxTime, *parse_annotated(iv.mark)) for iv in tier]


def _festvox_lab(path: Path):
    """CMU ARCTIC labels: a header closed by '#', then lines 'end_time colour phone'."""
    out, start, body = [], 0.0, False
    for line in path.read_text().splitlines():
        if line.strip() == "#":
            body = True
        elif body and line.strip():
            end, _, phone = line.split()[:3]
            out.append((start, float(end), phone_id(phone)))
            start = float(end)
    return out


@lru_cache(maxsize=None)
def _festvox_prompts(path: Path) -> dict:
    """CMU ARCTIC prompts: lines '( arctic_a0001 "Author of the danger trail." )'."""
    return dict(re.findall(r'\(\s*(\S+)\s+"(.*)"\s*\)', path.read_text()))


def utterances(l2_root, cmu_root=None, align_root=None) -> list[Utterance]:
    """Every utterance that has audio and an alignment. CMU ARCTIC (accent "native") is optional.

    align_root: if given, every speaker of both corpora is read from one forced
    alignment, <align_root>/<SPEAKER>/<utt>.TextGrid (Montreal Forced Aligner
    output), instead of the alignments shipped with each corpus. Two corpora
    aligned by two aligners differ in boundaries as well as in accent.
    """
    out = []
    own = lambda spk, shipped: (Path(align_root) / spk / f"{shipped.stem}.TextGrid") if align_root else shipped
    for accent, speakers in L2_ARCTIC.items():
        for spk in speakers:
            d = Path(l2_root) / spk                       # flat layout, as released
            if not d.exists():
                d = Path(l2_root) / accent / spk          # or sorted into accent folders
            for wav in sorted((d / "wav").glob("*.wav")):
                align = own(spk, d / "textgrid" / f"{wav.stem}.TextGrid")
                if align.exists():
                    out.append(Utterance(spk, accent, wav.stem, wav, align))
    for accent, speakers in (CMU_ARCTIC.items() if cmu_root else ()):
        for spk in speakers:
            d = Path(cmu_root) / f"cmu_us_{spk}_arctic"
            for wav in sorted((d / "wav").glob("*.wav")):
                align = own(spk, d / "lab" / f"{wav.stem}.lab")
                if align.exists():
                    out.append(Utterance(spk, accent, wav.stem, wav, align))
    return out
