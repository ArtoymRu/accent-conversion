from pathlib import Path
import json, hashlib, os, platform, shutil, subprocess
from collections import Counter
from importlib.metadata import version
import numpy as np
from .clp_prepare import digest


def main():
    p = Path("results/recovery")
    p.mkdir(exist_ok=True)
    env = dict(
        uname=platform.platform(),
        cpu=os.cpu_count(),
        quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        ram=Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        free_disk=shutil.disk_usage(".").free,
        packages={
            k: version(k)
            for k in "transformers torch numpy scipy pandas matplotlib scikit-learn safetensors soundfile".split()
        },
        gpu=Path("/dev/nvidia0").exists(),
    )
    panel = json.load(open("results/conditional/inputs.json"))["panel"]
    assert digest("cache/clp01/state6.npz") == panel
    backup = Path("/workspace/CLP01-state6.npz")
    env["panel"] = panel
    env["same_device_copy"] = (
        backup.exists()
        and digest(backup) == panel
        and backup.stat().st_dev == p.stat().st_dev
    )
    env["features"] = {}
    for key in sorted(Path("cache/features").iterdir()):
        kinds = Counter()
        for x in key.rglob("*.npz"):
            with np.load(x, allow_pickle=False) as z:
                kinds[",".join(sorted(z.files))] += 1
        env["features"][key.name] = kinds
    env["prior_runs"] = {}
    for f in sorted(Path("results/logs/runs").glob("*/run.json")):
        if f.parent.name.startswith("recovery-"):
            continue
        r = json.loads(f.read_text())
        sha = r.get("git_sha")
        env["prior_runs"][f.parent.name] = dict(
            logs=all((f.parent / k).exists() for k in ["stdout.txt", "stderr.txt"]),
            complete=all(
                k in r
                for k in [
                    "started",
                    "finished",
                    "elapsed_s",
                    "exit_code",
                    "command",
                    "git_sha",
                ]
            ),
            source=bool(
                sha and subprocess.run(["git", "cat-file", "-e", sha]).returncode == 0
            ),
        )
    print({k: v for k, v in env.items() if k != "prior_runs"})
    print(
        "incomplete",
        [(k, v) for k, v in env["prior_runs"].items() if not all(v.values())],
    )
    (p / "inventory.json").write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    main()
