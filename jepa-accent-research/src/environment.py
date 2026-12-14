"""Record the actual host and merge the five independent benchmarks."""

import importlib.metadata as metadata
import json, os, platform, shutil
from pathlib import Path
import torch
import pandas as pd
from .real import MODELS, LOG, OUT, panel

if __name__ == "__main__":
    df = pd.concat([pd.read_csv(LOG / (k + "_benchmark.csv")) for k in sorted(MODELS)])
    df.to_csv(OUT / "runtime_benchmark.csv", index=False)
    panel("pilot").sample(10, random_state=17)[
        ["speaker", "utterance", "sha256"]
    ].to_csv(LOG / "benchmark_sample.csv", index=False)
    cpu = next(
        s.split(":")[-1].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if "model name" in s
    )
    env = dict(
        python=platform.python_version(),
        system=platform.platform(),
        cpu=cpu,
        available_cpus=os.cpu_count(),
        cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        ram_max=Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        disk_free_gib=shutil.disk_usage(".").free / 2**30,
        device="cpu",
        cuda=torch.cuda.is_available(),
        torch_threads=2,
        batch=1,
        packages={
            k: metadata.version(k)
            for k in "torch transformers numpy scipy scikit-learn matplotlib pandas pyarrow umap-learn numba pynndescent soundfile llvmlite huggingface-hub".split()
        },
    )
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
