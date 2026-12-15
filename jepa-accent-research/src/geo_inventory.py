"""Release inventory. Freeze only original runs even after subsequent replays."""

import json, subprocess
from pathlib import Path
import pandas as pd
from .geo_extract import C, OUT, OLD, save, sha
from .corpus import CFG
from .real import MODELS


def capture():
    assert not pd.read_csv(OUT / "gates.csv").passed.any()
    experiments = [
        (
            "GEO-00",
            "INV-01",
            "Does previous work settle the proposed distinction?",
            ["recovery"],
            "research/GEOMETRY_LITERATURE_REVIEW.md",
            "Source screen and read-only cache audit",
            "Test only excess after controls",
        ),
        (
            "GEO-01",
            "GEO-00",
            "Does utterance-specific energy rise disproportionately?",
            [
                "public-check",
                *["extract-" + m for m in C["models"]],
                "geometry",
                "affine",
            ],
            "results/geometry/geometry_contrasts.csv",
            "Sparse replay and full covariance rank verified",
            "Common offset dominates, centered temporal share falls",
        ),
        (
            "GEO-02",
            "GEO-01",
            "Is the global and local allocation of speech information distinctive?",
            ["information", "check", "plot", "plot-final"],
            "results/geometry/gates.csv",
            "Recomputed paired verification, counts, rank and energy identities",
            "NO-GO. Both readout gates failed",
        ),
        (
            "GEO-03",
            "GEO-02",
            "Does a qualifying effect replicate independently?",
            [],
            "NOT RUN",
            "NOT RUN",
            "No qualifying effect",
        ),
    ]
    reg = []
    execution = []
    for code, parent, hyp, runs, evidence, verification, decision in experiments:
        records = []
        for name in runs:
            run = "geo-" + name
            p = Path("results/logs/runs") / run
            meta = json.loads((p / "run.json").read_text())
            assert (
                meta["exit_code"] == 0 and meta["branch"] == "research/jepa-accent-ot"
            )
            records.append(
                dict(
                    run=run,
                    **{
                        k: meta[k]
                        for k in [
                            "started",
                            "finished",
                            "elapsed_s",
                            "exit_code",
                            "git_sha",
                            "command",
                        ]
                    },
                )
            )
        execution.extend(records)
        reg.append(
            dict(
                id=code,
                parent=parent,
                hypothesis=hyp,
                status="COMPLETED" if runs else "NOT RUN",
                dataset_revision=(
                    "Literature and recovery"
                    if code == "GEO-00"
                    else CFG["dataset"] + "@" + CFG["revision"] if runs else "NOT RUN"
                ),
                model_revisions=(
                    "|".join(m + "@" + MODELS[m]["revision"] for m in C["models"])
                    if runs
                    else "NOT RUN"
                ),
                configs=(
                    "research/GEOMETRY_PROTOCOL.md|configs/geo.json|configs/inv_panel.csv"
                    if code != "GEO-00"
                    else evidence
                ),
                source_commits="|".join(sorted(set(x["git_sha"] for x in records)))
                or "NOT RUN",
                runtime_s=round(sum(x["elapsed_s"] for x in records), 4),
                runs="|".join(x["run"] for x in records) or "NOT RUN",
                results=evidence,
                verification=verification,
                decision=decision,
            )
        )
    save(reg, "registry")
    save(sorted(execution, key=lambda x: x["started"]), "execution")
    files = []

    def add(p, h, stage, storage):
        assert sha(p) == h
        files.append(
            dict(
                path=str(p),
                sha256=h,
                bytes=Path(p).stat().st_size,
                stage=stage,
                storage=storage,
            )
        )

    for r in pd.read_csv(OLD / "private_files.csv").itertuples():
        add(
            r.path,
            r.sha256,
            "INV inputs and caches",
            "local verified, consult recovery audit",
        )
    for m in C["models"]:
        for r in pd.read_csv(OUT / f"private_{m}.csv").itertuples():
            add(r.path, r.digest, "GEO trajectory", "local only")
            p = Path(r.path).with_suffix(".sha256")
            assert p.read_text() == r.digest
            add(p, sha(p), "GEO digest sidecar", "local only")
    add(
        "cache/geo/remote/SHA256SUMS",
        "b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb",
        "GEO bucket manifest",
        "verified read-back",
    )
    for p in sorted(Path("cache/geo").glob("*.*")):
        if p.suffix in [".tex", ".txt", ".json", ".log"]:
            add(p, sha(p), "literature scratch", "local only")
    paths = [
        "src/geo*.py",
        "src/registry.py",
        "configs/geo.json",
        "configs/models.json",
        "configs/real.json",
        "configs/inv_panel.csv",
        "results/logs/runs/geo-*",
        "results/geometry/*",
        "research/GEOMETRY_*",
        "results/GEOMETRY_REPORT.md",
    ]
    for name in subprocess.check_output(
        ["git", "ls-files", "--", *paths], text=True
    ).splitlines():
        if Path(name).name in [
            "artifact_inventory.csv",
            "SHA256SUMS",
            "execution.csv",
            "registry.csv",
        ]:
            continue
        add(name, sha(name), "GEO public evidence", "Git")
    for name in ["execution.csv", "registry.csv"]:
        add(OUT / name, sha(OUT / name), "GEO public evidence", "Git")
    save(files, "artifact_inventory")
    print(pd.DataFrame(files).groupby("stage").bytes.agg(["size", "sum"]))
    print("seconds", sum(x["elapsed_s"] for x in execution))


if __name__ == "__main__":
    capture()
