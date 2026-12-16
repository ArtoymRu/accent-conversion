"""Check bytes on this host and freeze the original negative pilot run set."""

import json, subprocess
from pathlib import Path
import pandas as pd
from .voe_select import save, OUT, CACHE, sha
from .real import MODELS
from .corpus import CFG


def audit():
    files = []

    def add(p, stage, h=None):
        p = Path(p)
        actual = sha(p)
        if h is not None:
            assert actual == h, p
        files.append(
            dict(
                path=str(p),
                stage=stage,
                sha256=actual,
                bytes=p.stat().st_size,
                availability="Git" if stage == "released" else "verified locally",
            )
        )

    for x in pd.read_csv("results/invariance/private_files.csv").itertuples():
        if x.path.startswith(
            (
                "cache/raw/",
                "cache/invariance/jepa/",
                "cache/invariance/snapshots/jepa/",
                "cache/invariance/snapshots/hubert/",
            )
        ):
            add(x.path, "input", x.sha256)
    for r in pd.read_csv(OUT / "pilot/events.csv").itertuples():
        add(CACHE / "audio" / (r.sha256 + ".flac"), "audio", r.sha256)
    for r in pd.read_csv(OUT / "pilot/inventory.csv").itertuples():
        add(r.path, "tensor", r.sha256)
        q = Path(r.path).with_suffix(".sha256")
        assert q.read_text() == r.sha256
        add(q, "sidecar")
    for p in sorted(CACHE.glob("*.*")):
        if p.is_file():
            add(p, "screen scratch")
    for p in subprocess.check_output(
        [
            "git",
            "ls-files",
            "--",
            "src/voe*.py",
            "src/registry.py",
            "configs/voe.json",
            "configs/tlp01.json",
            "configs/real.json",
            "configs/models.json",
            "research/SURPRISE*",
            "results/logs/runs/voe-*",
            "results/surprise/*",
            "results/SURPRISE_REPORT.md",
        ],
        text=True,
    ).splitlines():
        if Path(p).name not in [
            "artifact_inventory.csv",
            "registry.csv",
            "execution.csv",
            "SHA256SUMS",
        ]:
            add(p, "released")
    for f in ["execution.csv", "registry.csv"]:
        add(OUT / f, "released")
    save(files, "artifact_inventory")
    print(pd.DataFrame(files).groupby("stage").bytes.agg(["size", "sum"]))


def index():
    assert not pd.read_csv(OUT / "pilot/gate.csv").passed.any()
    ex = []
    reg = []
    cfg = json.load(open("configs/tlp01.json"))
    specs = [
        (
            "VOE-00",
            "GEO-02",
            "Is a fixed event speaker swap distinct from established comparisons?",
            ["recovery"],
            "research/SURPRISE_LITERATURE_REVIEW.md",
            "Source and bucket manifest checked",
            "Proceed to pilot only",
        ),
        (
            "VOE-01",
            "VOE-00",
            "Does mismatched speaker context raise fixed EMA error?",
            ["select-pilot", "alignment", "extract-pilot", "score-pilot"],
            "results/surprise/pilot/paired.csv",
            "Manual alignment and 48 deletion substitutions",
            "Positive pilot response only",
        ),
        (
            "VOE-02",
            "VOE-01",
            "Does discrimination exceed acoustic and interpolation controls?",
            ["reduce-pilot", "verify-pilot", "figures", "vector"],
            "results/surprise/pilot/gate.csv",
            "Archived tensors and scores verified",
            "NO-GO. Guard, reference and baseline gates fail",
        ),
        (
            "VOE-03",
            "VOE-02",
            "Is there an independently justified linguistic violation?",
            [],
            "NOT RUN",
            "NOT RUN",
            "Deferred, no validated contrast",
        ),
        (
            "VOE-04",
            "VOE-02",
            "Is a robust effect prospective?",
            [],
            "NOT RUN",
            "NOT RUN",
            "Robustness gate failed",
        ),
    ]
    for k, parent, hyp, runs, output, verified, decision in specs:
        r = []
        for label in runs:
            name = "voe-" + label
            d = json.loads((Path("results/logs/runs") / name / "run.json").read_text())
            assert d["exit_code"] == 0 and d["branch"] == "research/jepa-accent-ot"
            r.append(
                dict(
                    run=name,
                    **{
                        v: d[v]
                        for v in [
                            "command",
                            "started",
                            "finished",
                            "elapsed_s",
                            "git_sha",
                            "exit_code",
                        ]
                    }
                )
            )
        ex += r
        reg.append(
            dict(
                id=k,
                parent=parent,
                hypothesis=hyp,
                status="COMPLETED" if r else "NOT RUN",
                dataset_revision=(
                    "Literature and recovery"
                    if k == "VOE-00"
                    else CFG["dataset"] + "@" + CFG["revision"] if r else "NOT RUN"
                ),
                model_revisions=(
                    "|".join(
                        m + "@" + MODELS[m]["revision"] for m in ["jepa", "hubert"]
                    )
                    + "|extras@"
                    + cfg["extras"]
                    if r
                    else "NOT RUN"
                ),
                configs=(
                    "research/SURPRISE_PROTOCOL.md|configs/voe.json|configs/tlp01.json"
                    if k != "VOE-00"
                    else output
                ),
                source_commits="|".join(sorted(set(a["git_sha"] for a in r)))
                or "NOT RUN",
                runtime_s=round(sum(a["elapsed_s"] for a in r), 4),
                runs="|".join(a["run"] for a in r) or "NOT RUN",
                results=output,
                verification=verified,
                decision=decision,
            )
        )
    save(reg, "registry")
    save(sorted(ex, key=lambda a: a["started"]), "execution")
    print(
        "Elapsed seconds, summed over recorded processes",
        sum(r["elapsed_s"] for r in ex),
    )


if __name__ == "__main__":
    index()
    audit()
