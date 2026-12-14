import argparse, json, platform
from pathlib import Path
from importlib.metadata import version
from threadpoolctl import threadpool_limits
from src.datasets import synthetic, acoustic, SPEAKERS
from src.encoders import extract
from src.probing import evaluate
from src.figures import plot


def main():
    models = json.loads(Path("configs/models.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument(
        "--model", choices=["mfcc", "synthetic", *models], default="synthetic"
    )
    parser.add_argument("--root")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--out", default="results")
    parser.add_argument("--trust-jepa", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if (
        len(set(cfg["accents"])) != len(cfg["accents"])
        or len(cfg["accents"]) < 2
        or cfg["prompts"] < 2
        or cfg["ridge"] <= 0
    ):
        parser.error("Require distinct L1s, >=2 prompts and positive ridge")
    if (args.model == "mfcc") != (not cfg.get("paired", True)):
        parser.error("Use configs/acoustic.json only with mfcc")
    if args.model == "mfcc":
        features, meta = acoustic(cfg)
    elif args.model == "synthetic":
        features, meta = synthetic(cfg), dict(model="synthetic")
    else:
        if not args.root or (args.model == "jepa" and not args.trust_jepa):
            parser.error(
                "Supply --root and for Speech-JEPA review code and pass --trust-jepa"
            )
        features, meta = extract(
            Path(args.root), cfg, models[args.model], args.cache, args.model == "jepa"
        )
    out = Path(args.out) / Path(args.config).stem / args.model
    out.mkdir(parents=True, exist_ok=True)
    meta.update(
        config=cfg,
        python=platform.python_version(),
        versions={
            p: version(p)
            for p in ["numpy", "scipy", "matplotlib", "scikit-learn", "pandas"]
        },
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    with threadpool_limits(1):
        rows = list(evaluate(features, cfg))
    import pandas as pd

    df = pd.DataFrame(rows)
    df.insert(0, "model", args.model)
    df.to_csv(out / "metrics.csv", index=False)
    keys = ["model", "layer", "fold"]
    df.drop_duplicates(keys)[
        keys + ["balanced_accuracy", "macro_f1", "silhouette"]
    ].to_csv(out / "probe.csv", index=False)
    scores = [
        k
        for k in ["energy", "target_rate", "displacement", "paired_rmse", "retrieval"]
        if k in df
    ]
    folds = df.groupby(keys + ["method"])[scores].mean()
    folds.to_csv(out / "folds.csv")
    folds.groupby(["model", "layer", "method"]).mean().to_csv(out / "summary.csv")
    pd.json_normalize({k: v for k, v in meta.items() if k != "files"}).to_csv(
        out / "run.csv", index=False
    )
    if "files" in meta:
        pd.DataFrame(meta["files"]).to_csv(out / "samples.csv", index=False)
    if args.model != "synthetic":
        pd.DataFrame(
            [
                dict(accent=l, fold=f, held_out=s)
                for l in cfg["accents"]
                for f, s in enumerate(SPEAKERS[l].split())
            ]
        ).to_csv(out / "splits.csv", index=False)
    plot(rows, out, args.model)
    print(out, len(rows), "rows")


if __name__ == "__main__":
    main()
