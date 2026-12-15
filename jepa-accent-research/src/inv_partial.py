"""Read back incomplete predictive payload to a separate cache. Never mark complete."""

import os, csv, hashlib
from pathlib import Path
from huggingface_hub import HfApi


def audit():
    prefix = "PREDICTIVE-01ba54851e83/"
    bucket = "ArtemRu/jepa-accent-artifacts"
    api = HfApi(token=os.environ["HF_TOKEN"])
    assert api.bucket_info(bucket).private
    inventory = {
        r["path"]: r
        for r in csv.DictReader(open("results/predictive_backup_files.csv"))
    }
    root = Path("cache/invariance/partial") / prefix
    selected = []
    for item in api.list_bucket_tree(bucket, prefix=prefix, recursive=True):
        if item.type != "file":
            continue
        rel = item.path.removeprefix(prefix)
        if rel not in inventory:
            continue
        dest = root / rel
        assert dest.resolve().is_relative_to(root.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        selected.append((item.path, dest))
    for i in range(0, len(selected), 8):
        batch = [
            (k, p.with_suffix(".partial"))
            for k, p in selected[i : i + 8]
            if not p.exists()
        ]
        if batch:
            api.download_bucket_files(bucket, files=batch, raise_on_missing_files=True)
        for k, p in selected[i : i + 8]:
            entry = inventory[k.removeprefix(prefix)]
            t = p if p.exists() else p.with_suffix(".partial")
            assert hashlib.sha256(t.read_bytes()).hexdigest() == entry["sha256"]
            if t != p:
                t.replace(p)
        print("verified through", i + len(selected[i : i + 8]), flush=True)
    with open("results/invariance/partial.csv", "w") as f:
        writer = csv.DictWriter(
            f, lineterminator="\n", fieldnames=["path", "bytes", "sha256"]
        )
        writer.writeheader()
        for k, p in selected:
            writer.writerow(inventory[k.removeprefix(prefix)])
    print(
        "verified",
        len(selected),
        "payload expected",
        len(inventory),
        "plus checksum manifest",
    )


if __name__ == "__main__":
    try:
        audit()
    except Exception as exc:
        raise RuntimeError(type(exc).__name__ + " (details withheld)") from None
