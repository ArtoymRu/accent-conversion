import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(rows, out, title):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    layers = sorted({r["layer"] for r in rows})
    groups = [
        (
            "probe",
            [("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro F1")],
        ),
        ("geometry", [("silhouette", "L1 silhouette")]),
        (
            "transport",
            [
                ("energy", "Energy statistic"),
                ("paired_rmse", "Paired RMSE"),
                ("retrieval", "Prompt recall@1"),
                ("target_rate", "Target prediction rate"),
                ("displacement", "RMS displacement"),
            ],
        ),
    ]
    for name, metrics in groups:
        metrics = [(k, v) for k, v in metrics if k in rows[0]]
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(3.25 * len(metrics), 3.1),
            layout="constrained",
            squeeze=False,
        )
        fig.suptitle(title + "  ·  mean and fold range")
        for ax, (key, label) in zip(axes[0], metrics):
            methods = (
                ["Identity", "Arithmetic", "Gaussian OT"]
                if name == "transport"
                else ["Identity"]
            )
            for method, color, marker in zip(
                methods, ["#444444", "#0072B2", "#D55E00"], "os^"
            ):
                values = np.array(
                    [
                        [
                            np.mean(
                                [
                                    r[key]
                                    for r in rows
                                    if r["layer"] == l
                                    and r["method"] == method
                                    and r["fold"] == f
                                ]
                            )
                            for l in layers
                        ]
                        for f in range(4)
                    ]
                )
                if len(layers) == 1:
                    mean = values.mean()
                    ax.errorbar(
                        [methods.index(method)],
                        [mean],
                        yerr=[[mean - values.min()], [values.max() - mean]],
                        color=color,
                        marker=marker,
                        capsize=4,
                        label=method,
                    )
                    continue
                ax.plot(
                    layers,
                    values.mean(0),
                    marker=marker,
                    color=color,
                    label=method,
                    ms=4,
                )
                ax.fill_between(
                    layers, values.min(0), values.max(0), color=color, alpha=0.12
                )
            ax.set(xlabel="Hidden state index", ylabel=label, xticks=layers)
            if len(layers) == 1:
                ax.set(
                    xlabel="",
                    xticks=range(len(methods)),
                    xticklabels=methods if len(methods) > 1 else [title],
                )
            ax.grid(axis="y", alpha=0.2)
            if key in ["balanced_accuracy", "macro_f1", "retrieval", "target_rate"]:
                ax.set_ylim(-0.03, 1.03)
        if name == "transport" and len(layers) > 1:
            fig.legend(loc="outside lower center", ncols=3)
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"{name}.{ext}", dpi=400)
        plt.close(fig)
