"""Run one experiment with an immutable command record and split terminal logs."""

import datetime as dt
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main():
    name, *command = sys.argv[1:]
    run = Path("results/logs/runs") / name
    if run.exists():
        run = run.with_name(name + "-" + str(time.time_ns()))
    run.mkdir(parents=True)
    paths = [
        "src",
        "research",
        "results/scale/jepa_hashes.csv",
        "results/scale/hubert_hashes.csv",
        "configs",
        "research.txt",
        "analyze.sh",
        "extract.sh",
        "test_real.py",
        "results/dataset_manifest.csv",
    ]
    dirty = git("status", "--porcelain", "--", *paths)
    if dirty:
        raise RuntimeError("Commit source and manifest before execution: " + dirty)
    files = git("ls-files", "--", *paths).splitlines()
    env = {
        k: os.environ[k]
        for k in [
            "SNAPSHOTS",
            "HF_HOME",
            "HF_HUB_OFFLINE",
            "HF_HUB_DISABLE_PROGRESS_BARS",
            "NUMBA_CACHE_DIR",
            "NUMBA_NUM_THREADS",
            "MPLCONFIGDIR",
            "XDG_CACHE_HOME",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "RECOMPUTE",
            "JEPA_ROOT",
        ]
        if k in os.environ
    }
    meta = dict(
        command=shlex.join(command),
        cwd=os.getcwd(),
        env=env,
        python=sys.version,
        git_sha=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        source_sha256={
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files
        },
        config=json.loads(Path("configs/real.json").read_text()),
        checkpoints=json.loads(Path("configs/models.json").read_text()),
        system=platform.platform(),
        started=now(),
    )
    log = run / "run.json"
    log.write_text(json.dumps(meta, indent=2))
    start = time.perf_counter()
    with (run / "stdout.txt").open("wb") as out, (run / "stderr.txt").open("wb") as err:
        result = subprocess.run(command, stdout=out, stderr=err)
    meta.update(
        elapsed_s=time.perf_counter() - start,
        finished=now(),
        exit_code=result.returncode,
    )
    log.write_text(json.dumps(meta, indent=2))
    print(name, result.returncode, meta["elapsed_s"], flush=True)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
