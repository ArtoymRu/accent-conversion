"""After the pilots, launch complete balanced panels only within their projected budgets."""

from pathlib import Path
import json, subprocess, sys, time
import pandas as pd

R = Path("results/invariance")


def run(*args):
    subprocess.run(
        [sys.executable, "-m", "src.record", args[0], sys.executable, "-m", *args[1:]],
        check=True,
    )


def elapsed(name):
    log = json.load(open(R.parent / "logs/runs" / name / "run.json"))
    assert log["exit_code"] == 0
    return log["elapsed_s"]


def main():
    static = pd.read_csv(R / "projection.csv")
    assert len(static) == 4
    previous = sum(
        elapsed("inv-" + x)
        for x in ["predict-pilot", "predict-check", "temporal-pilot", "temporal-check"]
    )
    p = pd.read_csv(R / "predict_pilot_jepa_inventory.csv")
    assert len(p) == 8
    cost = 40 * p.seconds.mean() + elapsed("inv-predict-pilot") - p.seconds.sum()
    print(
        "masked and temporal pilot seconds",
        previous,
        "project additional masked seconds",
        cost,
        "static expansion seconds",
        static.project_40_more_s.sum(),
        flush=True,
    )
    if previous + cost <= 1800:
        run("inv-predict-dev", "src.inv_run", "predict", "dev", "jepa")
        run("inv-predict-dev-check", "src.inv_reduce", "predict", "dev")
        print(
            "masked and temporal total",
            previous + elapsed("inv-predict-dev") + elapsed("inv-predict-dev-check"),
            flush=True,
        )
    if static.project_40_more_s.sum() <= 1800:
        start = time.monotonic()
        for k in static.model:
            if time.monotonic() - start >= 1800:
                raise SystemExit("Static checkpoint at model boundary")
            run("inv-static-dev-" + k, "src.inv_run", "static", "dev", k)
        run("inv-static-dev-check", "src.inv_reduce", "static", "dev")
        run("inv-geometry-dev", "src.inv_geometry", "dev")
        print("static total", time.monotonic() - start)


if __name__ == "__main__":
    main()
