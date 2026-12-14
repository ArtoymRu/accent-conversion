"""Record the inventory at a requested pause, with no new inference."""

import datetime, hashlib, json
import pandas as pd
from .real import MODELS, cache, OUT, LOG, panel


def snapshot():
    data = panel("scale")
    ledger = []
    for k in MODELS:
        found = [
            cache(k) / (s + ".npz")
            for s in data.sha256
            if (cache(k) / (s + ".npz")).is_file()
        ]
        if len(found) < len(data):
            with (LOG / (k + "_pause.sha256")).open("w") as dest:
                for f in found:
                    with f.open("rb") as src:
                        dest.write(
                            hashlib.file_digest(src, "sha256").hexdigest()
                            + "  "
                            + str(f)
                            + "\n"
                        )
        log = LOG / "runs" / ("progress-" + k) / "run.json"
        verified = log.exists() and json.loads(log.read_text()).get("exit_code") == 0
        ledger.append(
            dict(
                model=k,
                cached=len(found),
                remaining=len(data) - len(found),
                full_panel_analysis="PASS" if verified else "NOT RUN",
            )
        )
    table = pd.DataFrame(ledger)
    table.to_csv(LOG / "pause.csv", index=False)
    print(table.to_string(index=False))
    md = [
        "# Paused checkpoint",
        "",
        datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "",
        "No automatic restart. The incomplete WavLM run was interrupted at the user’s request. A KeyboardInterrupt in its log records the pause. Each cache entry is finalized by atomic rename.",
        "",
        "| Model | Cached files | Remaining | Full analysis |",
        "|---|---:|---:|---|",
    ]
    for r in table.itertuples():
        md.append(
            f"| {r.model} | {r.cached} | {r.remaining} | {r.full_panel_analysis} |"
        )
    md += [
        "",
        "[Recorded counts](logs/pause.csv) · [Last verified comparative report](extended/experiment_report.md) · [Resume](../RESUME.md)",
        "",
        "The counts describe local cache files at the time of the pause. Only the numerical outputs, checksums, metadata, logs and source are in Git. The full five-way comparison on the larger panel is **NOT RUN**.",
    ]
    for k in table[table.full_panel_analysis == "PASS"].model:
        p = LOG / "runs" / ("progress-" + k) / "stdout.txt"
        md.extend(
            [
                "",
                f"## {k}",
                "",
                f"[Checks](logs/runs/progress-{k}/) · [Fold-level observations](scale/{k}_probes.csv) · [Directed pairs](scale/{k}_pairs.csv.gz)",
                "",
                "~~~text",
                p.read_text().strip(),
                "~~~",
            ]
        )
    (OUT / "pause.md").write_text("\n".join(md) + "\n")
    history = []
    for f in sorted((LOG / "runs").glob("*/run.json")):
        record = json.loads(f.read_text())
        if "finished" not in record:
            continue
        history.append(
            dict(
                run=f.parent.name,
                **{
                    key: record[key]
                    for key in [
                        "command",
                        "started",
                        "finished",
                        "elapsed_s",
                        "exit_code",
                        "git_sha",
                    ]
                },
                stdout=str(f.parent / "stdout.txt"),
                stderr=str(f.parent / "stderr.txt"),
            )
        )
    pd.DataFrame(history).sort_values("started").to_csv(
        LOG / "execution.csv", index=False
    )


if __name__ == "__main__":
    snapshot()
