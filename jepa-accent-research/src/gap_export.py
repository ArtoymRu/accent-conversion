"""Private, portable minimum for the proposed order diagnostic. Does not run it."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from .gap import read
from .temporal import R, panel, digest, atomic


def main(path):
    assert not path.exists()
    d = panel()
    pairs = list(read("jepa"))
    idx = d.index[d.role == "test"]
    ids = d.loc[idx, "sha256"].to_numpy(dtype="U64")
    refs = np.stack(
        [pairs[i][1]["target"][pairs[i][0].start : pairs[i][0].end] for i in idx]
    )
    pred = np.stack([pairs[i][1]["pretrained"] for i in idx])
    atomic(
        path,
        lambda p: np.savez_compressed(p, sha256=ids, reference=refs, predicted=pred),
    )
    moments = (
        pd.read_csv(R / "moments.csv.gz")
        .query("method=='Released'")
        .set_index("sha256")
    )
    with np.load(path, allow_pickle=False) as z:
        assert (
            np.array_equal(ids, z["sha256"])
            and np.array_equal(pred, z["predicted"])
            and np.array_equal(refs, z["reference"])
        )
        sse = np.square(
            z["predicted"].astype(float) - z["reference"].astype(float)
        ).sum(axis=(1, 2))
        np.testing.assert_allclose(
            sse, moments.loc[ids, "sse"].to_numpy(), rtol=1e-12, atol=1e-12
        )
    pd.DataFrame(
        [
            dict(
                file=path.name,
                sha256=digest(path),
                bytes=path.stat().st_size,
                examples=len(ids),
                frames=refs.shape[1],
                width=refs.shape[2],
            )
        ]
    ).to_csv(R / "export.csv", index=False)
    print(
        path.name,
        digest(path),
        path.stat().st_size,
        "bytes",
        len(ids),
        "verified examples",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
