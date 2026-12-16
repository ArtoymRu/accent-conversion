"""Experiment families with process-level provenance, including interrupted runs."""

import csv, json, re
from pathlib import Path
import pandas as pd

R = Path("results")


def build():
    configs = json.load(open("configs/models.json"))
    source = json.load(open("configs/real.json"))
    dataset = source["dataset"] + "@" + source["revision"]
    runs = {}
    for p in sorted((R / "logs/runs").glob("*/run.json")):
        r = json.loads(p.read_text())
        runs[p.parent.name] = dict(
            run=p.parent.name,
            **{
                k: r.get(k)
                for k in [
                    "command",
                    "started",
                    "finished",
                    "elapsed_s",
                    "exit_code",
                    "git_sha",
                ]
            },
            logs=str(p.parent),
        )
    families = []
    both = ["jepa", "hubert"]
    all_models = list(configs) + ["mfcc"]

    def add(
        code,
        parent,
        hypothesis,
        status,
        keys,
        config,
        pattern,
        path,
        verification,
        decision,
        data=dataset,
    ):
        stages = (
            [v for n, v in runs.items() if re.search(pattern, n)] if pattern else []
        )
        timing = sum(v["elapsed_s"] for v in stages if v["elapsed_s"] is not None)
        commits = sorted({v["git_sha"] for v in stages})
        pins = [
            key + "@" + configs[key]["revision"] if key in configs else key
            for key in keys
        ]
        if code.startswith("TLP") or code.startswith("JEPA-"):
            pins += ["extras@" + json.load(open("configs/tlp01.json"))["extras"]]
        families.append(
            dict(
                id=code,
                parent=parent,
                hypothesis=hypothesis,
                status=status,
                dataset_revision=data,
                model_revisions="|".join(pins),
                configs=config,
                source_commits="|".join(commits) or "UNRECORDED",
                runtime_s=(
                    round(timing, 6)
                    if stages and all(v["elapsed_s"] is not None for v in stages)
                    else "UNRECORDED" if status != "NOT RUN" else "NOT RUN"
                ),
                runs="|".join(x["run"] for x in stages),
                results=path,
                verification=verification,
                decision=decision,
            )
        )

    verified = "VERIFIED BY RECOMPUTATION"
    add(
        "SYN-01",
        "",
        "Does the synthetic pipeline execute?",
        "COMPLETED",
        ["synthetic"],
        "configs/pilot.json",
        None,
        "results/pilot/synthetic",
        "Legacy smoke",
        "Engineering only",
        "Generated seed 17",
    )
    add(
        "MFCC-01",
        "SYN-01",
        "Does a shift reduce unpaired distance?",
        "COMPLETED",
        ["static-mfcc"],
        "configs/acoustic.json",
        None,
        "results/acoustic/mfcc",
        "Legacy tables",
        "Replace unpaired data with matched recordings",
        pd.read_csv(R / "acoustic/mfcc/run.csv").sha256.iloc[0],
    )
    add(
        "BENCH-01",
        "MFCC-01",
        "Is single-record extraction repeatable?",
        "COMPLETED",
        all_models,
        "configs/real.json",
        r"^extract-smoke-",
        "results/runtime_benchmark.csv",
        "Logged repeat",
        "Retain deterministic caches",
    )
    for stage, code, parent, decision in [
        ("pilot", "MATCH-01", "BENCH-01", "Expand group coverage"),
        ("extended", "MATCH-02", "MATCH-01", "Check unseen texts and stronger control"),
    ]:
        add(
            code,
            parent,
            "Do group signals coexist with same-text retrieval under matched transformations?",
            "COMPLETED",
            all_models,
            "configs/real.json",
            f"^{stage}-|^(verify|figures)-{stage}$",
            "results/" + stage,
            verified,
            decision,
        )
    for e in both:
        add(
            "SCALE-" + e.upper(),
            "MATCH-02",
            "Do transfer and content move together on the full panel?",
            "COMPLETED",
            [e],
            "configs/real.json",
            f"^(extract-scale|scale-representation|scale-mappings|progress)-{e}$",
            "results/scale/" + e + "_pairs.csv.gz",
            "Per-model progress checks",
            "Use for stricter tests",
        )
    add(
        "SCALE-ALL",
        "MATCH-02",
        "Which baseline generalizes across all matched texts?",
        "PAUSED",
        all_models,
        "configs/real.json",
        "^extract-scale-wavlm$",
        "results/pause.md",
        "Full comparison NOT RUN",
        "Leave WavLM interrupted",
    )
    add(
        "CLP-01",
        "SCALE-JEPA|SCALE-HUBERT",
        "Does conditioned prediction outperform shift and ridge?",
        "COMPLETED",
        both,
        "configs/clp01.json|configs/clp01_gate.json",
        "^clp01-",
        "results/conditional/REPORT.md",
        verified,
        "Check nonlinearity with identical loss",
    )
    add(
        "RECOVERY-01",
        "CLP-01",
        "Are previous runs traceable and reusable?",
        "COMPLETED",
        both,
        "configs/models.json",
        "^recovery-02$",
        "results/recovery/inventory.json",
        "Local inventory and SHA check",
        "Independent backup unconfirmed",
    )
    add(
        "CLP-02",
        "CLP-01",
        "Does nonlinear prediction outperform a loss-matched affine head?",
        "COMPLETED",
        both,
        "configs/clp02.json|configs/clp02.lock|configs/clp01.json|configs/clp01_gate.json",
        "^clp02-",
        "results/clp02/effects.csv",
        verified,
        "Close pooled architecture search",
    )
    add(
        "JEPA-AUDIT",
        "RECOVERY-01",
        "Can the released predictor and EMA run separately?",
        "COMPLETED",
        both,
        "configs/tlp01.json",
        "^tlp01-smoke-",
        "results/tlp01/checkpoint.csv",
        "Strict load and perturbation smoke",
        "Use upstream decoder directly",
    )
    screen = R / "tlp02/screen_gate.json"
    if screen.exists():
        ok = json.loads(screen.read_text())["proceed"]
        add(
            "TLP-02-SCREEN",
            "TLP-01",
            "Do normalized time and the L1 readout support requested-attribute evaluation?",
            "COMPLETED",
            ["jepa"],
            "configs/tlp02.json|configs/tlp01.json",
            "^tlp02-(screen|verify)$",
            str(screen),
            verified,
            "Run conditional test" if ok else "Stop. Probe at chance",
        )
    for code, sub, hyp, parent in [
        (
            "TLP-01",
            "tlp01",
            "Can learned predictions recover structure in an acoustic hole?",
            "JEPA-AUDIT",
        ),
        (
            "TLP-02",
            "tlp02",
            "Can a requested condition steer temporal prediction with content retained?",
            "TLP-01",
        ),
    ]:
        gate = R / sub / "gate.json"
        exists = gate.exists()
        active = any(
            k.startswith(sub + "-") and "smoke" not in k and v["exit_code"] is None
            for k, v in runs.items()
        )
        decision = "Await evidence"
        if exists:
            passed = any(json.loads(gate.read_text()).values())
            decision = (
                (
                    "Advance to conditional feasibility"
                    if passed
                    else "Stop at temporal gate"
                )
                if code == "TLP-01"
                else (
                    "Require external replication"
                    if passed
                    else "Withhold conditional claim"
                )
            )
        elif (
            code == "TLP-02"
            and (R / "tlp01/gate.json").exists()
            and not any(json.load(open(R / "tlp01/gate.json")).values())
        ):
            decision = "Prerequisite failed"
        if code == "TLP-02" and screen.exists():
            parent = "TLP-02-SCREEN"
            if not ok:
                decision = "Blocked by training-only L1 screen"
        cfg = "configs/" + sub + ".json"
        add(
            code,
            parent,
            hyp,
            "COMPLETED" if exists else "RUNNING" if active else "NOT RUN",
            both if code == "TLP-01" else ["jepa"],
            cfg if Path(cfg).exists() else "research/TLP01.md",
            f"^{sub}-(?!smoke)" if code == "TLP-01" else "^tlp02-conditional",
            str(gate) if exists else "NOT RUN",
            verified if exists else "NOT RUN" if not active else "PENDING",
            decision,
        )
    for code, parent, hypothesis, protocol, pattern, evidence, decision in [
        ("TLP-03", "TLP-01", "Do gap metrics detect temporal corruption?", "research/TLP03.md", "^tlp03-", "results/tlp03/verification.csv", "Reversal insensitivity rejected; constant retrieval remains high"),
        ("TLP-04", "TLP-03", "How do context availability and horizon affect prediction?", "configs/tlp04.json|research/TLP04.md", "^tlp04-(?!radius)", "results/tlp04/effects.csv", "Bilateral benefit depends on horizon; no independent attribute control"),
        ("TLP-04-RADIUS", "TLP-04", "Does the decoder obey its finite context support?", "research/TLP04_RADIUS.md", "^tlp04-radius", "results/tlp04_radius/influence.csv", "Confirmed known support limit; not architectural novelty"),
        ("TLP-05", "TLP-03", "Does retrieval saturation transfer externally?", "research/TLP05.md|configs/tlp05.lock", "^tlp05-", "results/tlp05/gate.txt", "Frozen transfer criterion not passed; no external tuning"),
        ("TLP-06", "TLP-04", "Can boundary-seeded mask queries improve long-gap prediction?", "research/TLP06.md", "^tlp06-", "results/tlp06/gate.txt", "Both fixed strengths failed; stop direct mask seeding"),
    ]:
        done = evidence != "NOT RUN" and Path(evidence).exists()
        add(code, parent, hypothesis, "COMPLETED" if done else "NOT RUN", ["jepa"], protocol, pattern,
            evidence, "VERIFIED BY NUMERICAL RECOMPUTATION" if done else "NOT RUN", decision,
            data="Synthetic visible latent contexts; seeds17|31" if code == "TLP-04-RADIUS" else "openslr/librispeech_asr@71cacbfb7e2354c4226d01e70d77d5fca3d04ba1; test.clean 64 clips" if code == "TLP-05" else dataset)
    conditional = R / "tlp07"
    gate_path = conditional / "validation_gate.txt"
    done = gate_path.exists()
    passed = bool(json.load(open(gate_path))["passed"]) if done else False
    train_runs = [v for n,v in runs.items() if n.startswith("tlp07-train")]
    active = any(v["exit_code"] is None for v in train_runs)
    numerical_verified = done and (conditional/"verification.csv").exists() and "validation raw tensor" in (conditional/"verification.csv").read_text()
    add("TLP-07", "TLP-06", "Does correct calibrated context outperform query priors and a direct head?",
        "COMPLETED" if done else "RUNNING" if active else "PAUSED" if train_runs else "NOT RUN", ["jepa"],
        "research/TLP06_NEXT.md|research/TLP07_AMENDMENT.md|configs/tlp07.json|configs/tlp07_training.json",
        "^tlp07-(train|evaluate)", str(gate_path) if done else "results/tlp07", "VERIFIED BY NUMERICAL RECOMPUTATION" if numerical_verified else "PENDING",
        "Proceed to sealed test and readout gates" if passed else "Validation gate failed; test and TLP-08 NOT RUN" if done else "Fixed-budget fits; no validation selection")
    add("TLP-07-CACHE", "TLP-06", "Are excluded contexts recoverable and crop-equivalent?",
        "COMPLETED" if (conditional/"cache_validation.csv").exists() else "RUNNING", ["jepa"],
        "configs/tlp07.json", "^tlp07-(cohort|extract|gradient|cache|control)", "results/tlp07/verification.csv", "Deterministic cache and exclusion checks",
        "Reuse cached student states and clean targets; keep test sealed until gate")
    preservation_done = (conditional/"snapshot_verified.txt").exists()
    if preservation_done and (conditional/"snapshot_final.txt").exists():
        preservation_done = json.load(open(conditional/"snapshot_verified.txt"))["manifest_sha256"] == json.load(open(conditional/"snapshot_final.txt"))["manifest_sha256"]
    add("PRESERVE-02", "RECOVERY-01", "Can all reusable evidence be restored independently?",
        "COMPLETED" if preservation_done else "BLOCKED", ["jepa"], "results/tlp07/snapshot_phase0.txt|results/tlp07/snapshot_final.txt",
        "^tlp07-preservation", "results/tlp07/snapshot_verified.txt" if preservation_done else "results/tlp07/preservation_inventory.csv",
        "Remote restoration verified" if preservation_done else "Local hashes verified; remote transfer awaiting explicit authorization",
        "Keep immutable old snapshot unchanged")
    add("TLP-08", "TLP-07", "Can matched context selectively change speaker and content readouts?", "NOT RUN", ["jepa"],
        "research/TLP08_CONDITIONAL.md", None, "NOT RUN", "NOT RUN",
        "Conditional readout gate" if passed else "Blocked by TLP-07 gate" if done else "Await TLP-07 validation")
    # The INV handoff freezes its own run set including exploratory controls.
    # Do not infer new results from later replays of the same command.
    inv = R / "invariance/registry.csv"
    if inv.exists():
        with inv.open(newline="") as stream:
            families.extend(csv.DictReader(stream))
    geo = R / "geometry/registry.csv"
    if geo.exists():
        with geo.open(newline="") as stream:
            families.extend(csv.DictReader(stream))
    voe = R / "surprise/registry.csv"
    if voe.exists():
        with voe.open(newline="") as stream:
            families.extend(csv.DictReader(stream))
    assert len(families) == len({v["id"] for v in families})
    pd.DataFrame(families).to_csv("EXPERIMENT_REGISTRY.csv", index=False)
    pd.DataFrame(runs.values()).to_csv(R / "recovery/ledger.csv", index=False)
    print("Families", len(families), "processes", len(runs))


if __name__ == "__main__":
    build()
