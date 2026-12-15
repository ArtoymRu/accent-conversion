"""Conservative static expansion estimate from the nested file pilot."""

from .inv_audio import C, R
import pandas as pd
import json


def plan():
    rows = []
    for key in C["models"]:
        log = json.load(
            open(R.parent / "logs/runs" / ("inv-static-pilot-" + key) / "run.json")
        )
        assert log["exit_code"] == 0
        a = pd.read_csv(R / ("static_pilot_" + key + "_inventory.csv"))
        assert len(a) == 8 and not a.reused.any()
        cost = log["elapsed_s"]
        overhead = cost - a.seconds.sum()
        rows.append(
            dict(
                model=key,
                pilot_s=cost,
                seconds_per_clip=a.seconds.mean(),
                project_40_more_s=40 * a.seconds.mean() + overhead,
            )
        )
    d = pd.DataFrame(rows)
    print(d.to_string(index=False))
    print("expansion", d.project_40_more_s.sum(), flush=True)
    d.to_csv(R / "projection.csv", index=False)


if __name__ == "__main__":
    plan()
