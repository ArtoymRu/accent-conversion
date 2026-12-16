"""Writes colab/run_experiments.ipynb. Edit this file, not the notebook: python colab/build_notebook.py (from ot_accent/)."""
import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# ot_accent — experiments on Kaggle (or Colab)

Runs the journal in order: **T6 → S0 → extract → E0 → E1 → E4**, then (after the E0 gate) **M1 → R1 → E2-dev**.
The same notebook runs on **Kaggle** (recommended: a fixed weekly GPU quota, and *Save & Run All* runs in the
background with the browser closed) and on **Colab** (data on Google Drive). It detects which one it is on.

| What | Kaggle | Colab | In git? |
|---|---|---|---|
| Code | `/tmp/ot/accent-conversion`, cloned each session, branch `ot-paper` | `/content/accent-conversion` | yes |
| L2-ARCTIC (zip or folders) | a private Kaggle dataset attached as input, under `/kaggle/input/` | `MyDrive/ot_accent/l2arctic_source/` | no |
| CMU ARCTIC, MFA alignments, feature cache, audio | `/kaggle/working/ot_store/` (kept as the run's output) | `MyDrive/ot_accent/` | no |
| Results (csv, pdf, meta, logs), paper assets | pushed to `ot-paper` after every step | same | **yes** |

**Kaggle, once:** verify the phone number (needed for GPU and internet) → *Datasets → New dataset*, upload
L2-ARCTIC as you have it, keep it private → *Code → Import notebook* from this GitHub file →
*Add-ons → Secrets*: `GITHUB_TOKEN` (fine-grained token, repository `ArtoymRu/accent-conversion` only,
*Contents: Read and write*) → *Settings*: accelerator **GPU T4 ×2** (not P100), internet **on** → *Add input*:
the L2-ARCTIC dataset. Then **Save Version → Save & Run All**: it runs to the stop line without the browser.

**Part 2 on Kaggle:** add the output of the previous version as an input; its `ot_store/` (cache,
alignments) is copied back, so nothing is recomputed.

Every step is resumable: after a crash, run Setup again, then the interrupted step.
""")

md("## 0. Setup (run every session)")
code(r'''
GIT_NAME, GIT_EMAIL = "Artem Ostrovskii (notebook)", "ArtoymRu@users.noreply.github.com"
BRANCH = "ot-paper"

import os, subprocess, sys, time, shutil, json
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
if ON_KAGGLE:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret("GITHUB_TOKEN")
    STORE = Path("/kaggle/working/ot_store")            # saved as the output of a committed run
    SOURCE = Path("/kaggle/input")                      # the L2-ARCTIC dataset, attached as input
    WORK = Path("/tmp/ot")
else:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    TOKEN = userdata.get("GITHUB_TOKEN")
    STORE = Path("/content/drive/MyDrive/ot_accent")
    SOURCE = STORE / "l2arctic_source"
    WORK = Path("/content")
for d in ("cmu_arctic", "mfa_out", "cache", "results_backup"):
    (STORE / d).mkdir(parents=True, exist_ok=True)
if ON_KAGGLE:                                           # the store of an earlier run, attached as input
    for prev in Path("/kaggle/input").glob("*/ot_store"):
        subprocess.run(f"rsync -a --ignore-existing {prev}/ {STORE}/", shell=True)
        print("restored", prev)
DRIVE = STORE                                           # name used below
REPO = WORK / "accent-conversion"
OT = REPO / "ot_accent"
L2_LOCAL = WORK / "l2arctic"
MFA_IN = WORK / "mfa_in"
URL = f"https://x-access-token:{TOKEN}@github.com/ArtoymRu/accent-conversion.git"

def sh(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if r.stdout.strip(): print(r.stdout.strip()[-3000:])
    if r.returncode and check:
        print(r.stderr[-3000:]); raise RuntimeError(f"failed: {cmd.replace(TOKEN, '***')}")
    return r

WORK.mkdir(parents=True, exist_ok=True)
if not (REPO / ".git").exists():
    sh(f"git clone --depth 50 -b {BRANCH} {URL} {REPO}")
else:
    sh(f"git pull --rebase origin {BRANCH}", cwd=REPO)
sh(f'git config user.name "{GIT_NAME}" && git config user.email "{GIT_EMAIL}"', cwd=REPO)
sh("git log --oneline -3", cwd=REPO)
print("platform:", "Kaggle" if ON_KAGGLE else "Colab", "| store:", STORE)
''')
code(r'''
# Python packages; torch and torchaudio come with Colab and are not reinstalled
reqs = [l.strip() for l in open(OT / "requirements.txt") if l.strip() and not l.startswith("#")
        and l.split("=")[0].strip() not in ("torch", "torchaudio")]
sh(f"pip install -q {' '.join(reqs)}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
''')
code(r'''
# The Colab config: config.yaml with the paths of this layout. Committed, so every run's meta.json is reproducible.
import yaml
cfg = yaml.safe_load(open(OT / "config.yaml"))
cfg.update(l2_arctic=str(L2_LOCAL), cmu_arctic=str(DRIVE / "cmu_arctic"), alignments=str(DRIVE / "mfa_out"),
           cache=str(DRIVE / "cache"), results="results")
(OT / "colab").mkdir(exist_ok=True)
CONFIG = OT / "colab" / ("config.kaggle.yaml" if ON_KAGGLE else "config.colab.yaml")
CONFIG.write_text("# written by colab/run_experiments.ipynb from config.yaml; only the paths differ\n"
                  + yaml.safe_dump(cfg, sort_keys=False))
L2_SIX = ["arabic", "hindi", "korean", "mandarin", "spanish", "vietnamese"]
print(CONFIG.read_text())
''')
code(r'''
LOGS = OT / "results" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

def run(step, args):
    """python -m <args> in ot_accent/, output to the cell and to results/logs/<step>.log. Raises on failure."""
    cmd = f"{sys.executable} -m {args} --config colab/{CONFIG.name}"
    print(f"$ {cmd}\n")
    log = open(LOGS / f"{step}.log", "a")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {cmd}\n")
    p = subprocess.Popen(cmd, shell=True, cwd=OT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end=""); log.write(line)
    p.wait(); log.write(f"===== exit {p.returncode}\n"); log.close()
    if p.returncode:
        save(f"{step}: FAILED (exit {p.returncode}), log committed")
        raise RuntimeError(f"{step} failed, see results/logs/{step}.log")

def save(message):
    """Results, paper assets, logs and the Colab config to git; everything in results/ (audio too) to Drive."""
    sh(f"rsync -a {OT}/results/ {DRIVE}/results_backup/")
    sh(f"git add ot_accent/results ot_accent/paper ot_accent/colab/{CONFIG.name}", cwd=REPO)
    if sh("git diff --cached --quiet", cwd=REPO, check=False).returncode:
        sh(f'git commit -q -m "colab: {message}"', cwd=REPO)
    sh(f"git pull -q --rebase origin {BRANCH} && git push -q origin HEAD:{BRANCH}", cwd=REPO)
    print(f"saved: {message}")

def assets():
    run("paper_assets", "experiments.paper_assets")
    sh(f"{sys.executable} paper/build.py", cwd=OT, check=False)

save(f"setup: {CONFIG.name}")
''')

md(r"""
## 1. Data

L2-ARCTIC is unpacked to local disk when a step needs audio (T6, S0, extract). After `extract` the cache holds everything later steps need, and this cell can be skipped.
""")
code(r'''
L2_SPEAKERS = "ABA SKA YBAA ZHAA ASI RRBI SVBI TNI HJK HKK YDCK YKWK BWC LXC NCC TXHC EBVS ERMS MBMPS NJS HQTV PNV THV TLV".split()

def l2_ready(root):
    return all((Path(root) / s / "wav").is_dir() for s in L2_SPEAKERS)

def unpack_l2():
    if l2_ready(L2_LOCAL):
        return print("L2-ARCTIC already unpacked at", L2_LOCAL)
    src = SOURCE
    for cand in [src] + [p for p in src.rglob("*") if p.is_dir() and (p / "ABA").is_dir()]:
        if l2_ready(cand):                                  # unpacked folders on Drive: link, do not copy
            L2_LOCAL.unlink(missing_ok=True) if L2_LOCAL.is_symlink() else None
            L2_LOCAL.symlink_to(cand)
            return print("using unpacked folders on Drive:", cand)
    tmp = WORK / "l2_unzip"; tmp.mkdir(exist_ok=True)
    for z in sorted(src.rglob("*.zip")):
        sh(f'unzip -q -n "{z}" -d {tmp}')
    for _ in range(2):                                      # the release zip contains one zip per speaker
        for z in sorted(tmp.rglob("*.zip")):
            if z.stem in L2_SPEAKERS and not (L2_LOCAL / z.stem / "wav").is_dir():
                sh(f'unzip -q -n "{z}" -d {L2_LOCAL}')
    for s in L2_SPEAKERS:                                   # speaker folders unpacked directly
        if not (L2_LOCAL / s / "wav").is_dir():
            hit = [p for p in tmp.rglob(s) if (p / "wav").is_dir()]
            if hit:
                L2_LOCAL.mkdir(exist_ok=True); shutil.move(str(hit[0]), L2_LOCAL / s)
    missing = [s for s in L2_SPEAKERS if not (L2_LOCAL / s / "wav").is_dir()]
    print("L2-ARCTIC at", L2_LOCAL, "| missing:", missing or "none")
    assert not missing, f"L2-ARCTIC not found under {SOURCE}"

unpack_l2()
sh(f"ls {L2_LOCAL}/ABA")
''')
code(r'''
# CMU ARCTIC: four native speakers and ksp (Indian English, for M2). Once; stays on Drive.
CMU = DRIVE / "cmu_arctic"
for s in ["bdl", "slt", "clb", "rms", "ksp"]:
    if (CMU / f"cmu_us_{s}_arctic" / "wav").is_dir():
        continue
    for url in (f"http://festvox.org/cmu_arctic/packed/cmu_us_{s}_arctic.tar.bz2",
                f"http://www.speech.cs.cmu.edu/cmu_arctic/packed/cmu_us_{s}_arctic-0.95-release.tar.bz2"):
        if sh(f"wget -q -O {WORK}/{s}.tar.bz2 {url}", check=False).returncode == 0:
            sh(f"tar xjf {WORK}/{s}.tar.bz2 -C {CMU}"); break
    print(s, "ok" if (CMU / f"cmu_us_{s}_arctic" / "wav").is_dir() else "MISSING")
''')

md(r"""
## 2. T6 — one forced alignment for all 29 speakers (CPU, about 1–2 h, resumable)

Montreal Forced Aligner in its own micromamba environment, so the notebook kernel is not restarted. Each speaker is aligned separately into `mfa_out/<SPEAKER>/` and skipped once done.
""")
code(r'''
MM, ENV = f"{WORK}/bin/micromamba", f"{WORK}/mfa_env"
if not Path(f"{ENV}/bin/mfa").exists():
    sh(f"curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C {WORK} bin/micromamba")
    sh(f"{MM} create -y -q -p {ENV} -c conda-forge montreal-forced-aligner")
os.environ["MFA_ROOT_DIR"] = str(WORK / "mfa_root")
mfa = lambda args, check=True: sh(f"{MM} run -p {ENV} mfa {args}", check=check)
mfa("version")
mfa("model download acoustic english_us_arpa")
mfa("model download dictionary english_us_arpa")
''')
code(r'''
sh(f"{sys.executable} -m experiments.prepare_mfa --config colab/{CONFIG.name} --out {MFA_IN}", cwd=OT)
OUT, rows = DRIVE / "mfa_out", []
for spk in sorted(p.name for p in MFA_IN.iterdir()):
    n_in = len(list((MFA_IN / spk).glob("*.lab")))
    out = OUT / spk
    if not (out / ".done").exists():                       # one attempt per speaker; failures are logged, not retried
        t = time.time()
        r = mfa(f"align {MFA_IN / spk} english_us_arpa english_us_arpa {out} --clean --single_speaker "
                f"-j {os.cpu_count()}", check=False)
        for nested in out.rglob("*.TextGrid"):              # MFA may nest by speaker; flatten to <SPEAKER>/<utt>
            if nested.parent != out: shutil.move(str(nested), out / nested.name)
        (LOGS / "t6_mfa.log").open("a").write(f"{spk}: exit {r.returncode}, {time.time()-t:.0f}s\n{r.stderr[-2000:]}\n")
        if r.returncode == 0: (out / ".done").touch()
    n_out = len(list(out.glob("*.TextGrid")))
    rows.append(dict(speaker=spk, utterances=n_in, aligned=n_out))
    print(f"{spk:6s} {n_out:5d} / {n_in}")
import csv
with open(OT / "results" / "t6_alignment.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
save("T6: MFA alignment counts")
''')

md("## 3. S0 — data audit (CPU, minutes)")
code(r'''
run("s0_data", "experiments.s0_data")
save("S0: data audit")
''')

md(r"""
## 4. Extract — WavLM features into the cache (GPU, about 1 h, resumable per speaker)
After this, sections 1–2 are not needed again.
""")
code(r'''
run("extract", "experiments.extract")
sh(f"ls {DRIVE/'cache'} | wc -l")
save("extract: cache written (cache itself is on Drive, not in git)")
''')

md(r"""
## 5. E0 — channel gate (GPU, about 15 min)
**HUMAN:** after it runs, listen to `results_backup/e0_audio/` in the store (Kaggle: the run's output; Colab: Drive), two listeners.
""")
code(r'''
run("e0_channel", "experiments.e0_channel")
assets()
save("E0: channel gate, awaiting listening")
''')

md("## 6. E1 — where accent lives (CPU, minutes). The decision uses the six L2 accents only (amendment A1).")
code(r'''
run("e1_variance", "experiments.e1_variance --set 'accents=" + json.dumps(L2_SIX) + "'")
assets()
save("E1: variance components, six L2 accents")
''')

md("## 7. E4 — how many speakers a direction needs (CPU, minutes)")
code(r'''
run("e4_speaker_count", "experiments.e4_speaker_count --set 'accents=" + json.dumps(L2_SIX) + "'")
assets()
save("E4: speaker count")
''')

md(r"""
---
## Stop here and report
Tell Claude that sections 3–7 are pushed. It fills the journal logs from `results/` and the gates are decided together. Part 2 runs only after the E0 gate is passed and written in the journal.

## Part 2 (after the E0 gate)
""")
code(r'''
E0_PASSED = False          # set True only after listening and after the decision is in JOURNAL.md
# Part 2 cells below do nothing while this is False, so "Run all" ends cleanly here and the store is saved.
print("Part 2", "runs" if E0_PASSED else "skipped: E0 gate not passed yet")
''')
code(r'''
if E0_PASSED:
    # M1 (b): the same-accent control, all folds (nothing is tuned here)
    run("m1_same", "experiments.e2_maps --set pairs=same --set tag=same "
        "--set 'systems=[\"placebo\", \"placebo, matched\", \"global barycentre\", \"conditional barycentre\", \"PACE-like\"]'")
    assets()
    save("M1: same-accent control")
''')
code(r'''
if E0_PASSED:
    # R1: reproduce the baseline, development fold only; repeat with pace_dim = 4, 8, 32, 64 by changing the two values
    PACE_DIM = 16
    run(f"r1_d{PACE_DIM}", f"experiments.e2_maps --folds dev --set tag=r1_d{PACE_DIM} --set pace_dim={PACE_DIM} "
        "--set 'systems=[\"global barycentre\", \"PACE-like, stage 1\", \"PACE-like\"]' --set 'strengths=[0.43, 0.7, 1.0]'")
    save(f"R1: baseline reproduction, pace_dim={PACE_DIM}")
''')
code(r'''
if E0_PASSED:
    # E2-dev: tuning on fold 0, with the strength grid of amendment A1; then the power estimate (A7)
    run("e2_dev", "experiments.e2_maps --folds dev --set 'strengths=[-1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0]'")
    run("e2_dev_power", "experiments.e2_dev_power")
    save("E2-dev: development fold and power estimate")
''')
code(r'''
if E0_PASSED:
    # A10 and A12 on the saved development audio, and the A10 validity gate on natural speech of every fold.
    # Log the gate and the two checkpoints (config: phone_recognizer, asr_native) in the decisions log
    # before E2-test. Needs L2-ARCTIC unpacked (section 1): the gate reads its manual annotation.
    unpack_l2()
    run("rescore_dev", "experiments.rescore")
    assets()
    save("A10/A12: validity gate and development audio rescored")
''')
md("E2-test is run once, after the decisions log is filled. It is not in this notebook on purpose. "
   "After it, `python -m experiments.rescore` again scores its saved audio (finished rows are skipped).")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, "colab/run_experiments.ipynb")
print(len(C), "cells")
