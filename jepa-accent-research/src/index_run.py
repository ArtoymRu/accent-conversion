"""Write the run ledger and split indexes without recording machine credentials."""

from pathlib import Path
import pandas as pd
import json, datetime
from .real import OUT, LOG, MODELS, cache, panel


def index(stage):
    rows = []
    for f in sorted((LOG / "runs").glob("*/run.json")):
        meta = json.loads(f.read_text())
        if "finished" not in meta:
            continue
        rows.append(
            dict(
                run=f.parent.name,
                **{
                    k: meta[k]
                    for k in [
                        "command",
                        "started",
                        "finished",
                        "elapsed_s",
                        "exit_code",
                        "git_sha",
                    ]
                },
                stdout=str(f.parent / "stdout.txt"),
                stderr=str(f.parent / "stderr.txt")
            )
        )
    pd.DataFrame(rows).sort_values("started").to_csv(LOG / "execution.csv", index=False)
    df = panel(stage)
    ids = []
    for k in range(4):
        split = df[["speaker", "l1", "gender", "utterance", "prompt"]].copy()
        split["held_fold"] = k
        train = df.fold != k
        split["primary"] = train.map({True: "fit", False: "test"})
        for col, n in [("phone", 16), ("unseen", df.prompt.nunique())]:
            split[col] = "excluded"
            split.loc[train & (df.prompt < n // 2), col] = "fit"
            split.loc[~train & (df.prompt >= n // 2) & (df.prompt < n), col] = "test"
        split["verification"] = "excluded"
        split.loc[~train, "verification"] = (
            df.prompt < (df.prompt.nunique() + 1) // 2
        )[~train].map({True: "enroll", False: "test"})
        ids.append(split)
    pd.concat(ids).to_csv(OUT / stage / "splits.csv", index=False)
    files = []
    for key in MODELS:
        for r in df.itertuples():
            f = cache(key) / (r.sha256 + ".npz")
            files.append(
                dict(
                    model=key,
                    sha256_audio=r.sha256,
                    speaker=r.speaker,
                    utterance=r.utterance,
                    cache_mtime_utc=datetime.datetime.fromtimestamp(
                        f.stat().st_mtime, datetime.timezone.utc
                    ).isoformat(),
                    bytes=f.stat().st_size,
                )
            )
    pd.DataFrame(files).to_csv(OUT / stage / "cache_index.csv", index=False)


if __name__ == "__main__":
    import sys

    index(sys.argv[1])
