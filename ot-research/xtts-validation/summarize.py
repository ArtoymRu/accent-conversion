"""Summarize paired audio comparisons without treating prompts as independent speakers."""
import numpy as np

from common import C, directions, read, write


def main():
    scores = read("scores.csv")
    metrics = ["target_margin", "speaker_cos", "utmos"]
    summaries, contrasts = [], []
    for src, tgt, speaker in directions():
        subset = [s for s in scores if s["speaker"] == speaker]
        by_path = {}
        for s in subset:
            by_path.setdefault((s["method"], s["strength"]), []).append(s)
        for (method, strength), group in by_path.items():
            assert [int(s["text_id"]) for s in group] == list(range(len(C["texts"])))
            errors = sum(int(s["errors"]) for s in group)
            words = sum(int(s["words"]) for s in group)
            mean = {m:np.mean([float(s[m]) for s in group]) for m in metrics}
            info = dict(source=src, target=tgt, speaker=speaker, method=method, strength=strength)
            summaries.append(dict(**info, n=len(group), errors=errors, words=words, wer=errors/words,
                                  screen_pass=group[0]["screen_pass"], **mean))
            if method == "identity":
                continue
            comparators = [("identity","0")]
            if method != "centroid":
                comparators.append(("centroid",strength))
            if method == "entropic":
                comparators.append(("shrinkage",strength))
            for base, level in comparators:
                ref = by_path[base, level]
                stats = {}
                for m in metrics + ["errors"]:
                    delta = np.array([float(a[m])-float(b[m]) for a,b in zip(group, ref, strict=True)])
                    stats["delta_"+m] = delta.mean() if m != "errors" else delta.sum()
                    stats[m+"_higher"] = int((delta > 0).sum())
                    stats[m+"_lower"] = int((delta < 0).sum())
                contrasts.append(dict(**info, baseline=base, **stats))
    write("summary.csv", summaries)
    write("paired.csv", contrasts)


if __name__ == "__main__":
    main()
