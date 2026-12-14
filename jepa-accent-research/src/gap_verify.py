"""Standard library verification from published norms, products and gallery costs."""

from pathlib import Path
import math, gzip, csv, json, hashlib
from collections import defaultdict
from statistics import fmean

R = Path("results/tlp01")
C = json.loads(Path("configs/tlp01.json").read_text())


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    manifest = R / "manifest.csv"
    assert (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        == Path("configs/tlp01.lock").read_text().strip()
    )
    rows = list(csv.DictReader(manifest.open()))
    for key in ["speaker", "prompt", "transcript", "sha256"]:
        assert not (
            {r[key] for r in rows if r["role"] == "train"}
            & {r[key] for r in rows if r["role"] == "test"}
        )
    test = {r["sha256"]: r for r in rows if r["role"] == "test"}
    checks = []

    def check(k, c, x, y):
        err = abs(float(x) - float(y))
        assert err < 1e-10, (k, c, x, y)
        checks.append(("/".join(k), c, x, y, err))

    for e in ("jepa", "hubert"):
        logs = list(csv.DictReader((R / f"extract_{e}.csv").open()))
        assert [r["sha256"] for r in logs] == [r["sha256"] for r in rows]
        assert sum(v["perturbation_checked"] == "True" for v in logs) >= 2
        for r in logs:
            a, b, left, right = [int(r[k]) for k in ("start", "end", "left", "right")]
            assert (
                b - a == C["length"]
                and left == a * 320
                and right == (b - 1) * 320 + 400
            )
            assert (a - 2) * 320 + 400 <= left and (b + 1) * 320 >= right
    expected = {
        (e, m, s, h)
        for e in ("jepa", "hubert")
        for m in ["Mean", "Linear", "Nearest", "MLP"]
        + (["Released"] if e == "jepa" else [])
        for s in (list(map(str, C["seeds"])) if m == "MLP" else ["-1"])
        for h in test
    }
    grouped = defaultdict(list)
    with gzip.open(R / "moments.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("encoder", "method", "seed", "sha256"))
            expected.remove(key)
            ref = test[key[-1]]
            assert all(ref[k] == r[k] for k in ["speaker", "prompt", "fold"])
            d = json.loads(r["candidates"])
            gallery = [h for h, x in test.items() if x["speaker"] == r["speaker"]]
            idx = gallery.index(key[-1])
            assert idx == int(r["correct"]) and len(d) == len(gallery) == len(
                C["test_prompts"]
            )
            rank = sorted(range(len(d)), key=d.__getitem__).index(idx) + 1
            assert rank == int(r["rank"])
            v = lambda k: float(r[k])
            s = v("level_pred") + v("level_ref") - 2 * v("level_dot")
            check(key, "relative SSE", v("sse") / v("level_ref"), s / v("level_ref"))
            check(key, "diagonal", d[idx] / v("level_ref"), s / v("level_ref"))
            denom = math.sqrt(v("diff_pred") * v("diff_ref"))
            scores = (
                s / v("level_ref"),
                v("diff_dot") / denom if denom else 0,
                v("center_pred") / v("center_ref"),
                int(rank == 1),
            )
            for level in ("summary", "fold", "speaker", "seed", "prompt"):
                suffix = () if level == "summary" else (r[level],)
                grouped[(level,) + key[:2] + suffix].append(scores)
    assert not expected
    passes = defaultdict(list)
    for level in ("summary", "fold", "speaker", "seed", "prompt"):
        for r in csv.DictReader((R / (level + ".csv")).open()):
            k = (level, r["encoder"], r["method"]) + (
                () if level == "summary" else (r[level],)
            )
            avg = list(map(fmean, zip(*grouped.pop(k))))
            for c, y in zip(["nmse", "velocity", "variance", "hit"], avg):
                check(k, c, r[c], y)
            if level == "fold":
                ok = (
                    avg[0] < C["max_nmse"]
                    and avg[1] > C["min_velocity"]
                    and avg[2] > 0
                    and avg[3] > 1 / len(C["test_prompts"])
                )
                assert str(ok) == r["pass_fold"]
                if r["method"] in ["MLP", "Released"]:
                    passes[k[1:3]].append(ok)
    assert not grouped
    gate = {
        "/".join(k): all(v) and len(v) == len(C["test_folds"])
        for k, v in passes.items()
    }
    (R / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    with (R / "verification.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["key", "metric", "reported", "recomputed", "error"])
        w.writerows(checks)
    print("PASS", len(checks), max(z[-1] for z in checks), gate)


if __name__ == "__main__":
    main()
