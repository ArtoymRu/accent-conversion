# results

Written by the experiments, never by hand. Tables, figures and run metadata
are committed; audio (`*_audio/`) is not.

| File | Written by | Journal entry |
|---|---|---|
| `t6_alignment.csv` | `colab/run_experiments.ipynb` (MFA) | T6 |
| `logs/<step>.log` | `colab/run_experiments.ipynb`: console output of every step | all |
| `s0_speakers.csv`, `s0_phones.csv` | `experiments/s0_data.py` | S0 |
| `e0_channel.csv`, `e0_accent.csv`, `e0_audio/` | `experiments/e0_channel.py` | E0 |
| `e2_dev_power.csv` | `experiments/e2_dev_power.py` | E2-dev |
| `e1_variance.csv`, `e1_accent_id.csv`, `e1_variance.pdf` | `experiments/e1_variance.py` | E1 |
| `e4_speaker_count.csv`, `.pdf` | `experiments/e4_speaker_count.py` | E4 |
| `e2_maps.csv`, `e2_maps_summary.csv`, `e2_maps_frontier.pdf`, `e2_maps_audio/` | `experiments/e2_maps.py` | E2-dev (fold 0), E2-test (folds 1–3) |
| `e2_maps_<tag>.csv` and companions | `experiments/e2_maps.py --set tag=<tag>` | M1 (`same`), R1 (`r1`…), E5 (`S1`, `S2`, `plain`) |
| `<name>.meta.json` | every experiment | commit, config, command, time of the run |

`e2_maps*_audio/` (not in git; copied to the store) holds every scored clip as FLAC,
`fold<f>/<speaker>/identity/<utt>.flac` and
`fold<f>/<speaker>/<target>/<system>/s<strength>/<utt>.flac`, with `manifest.csv`
(one row per clip, with its text). Listening stimuli and metrics added after a run
are computed from these files, never by running the maps again. The top level
also keeps the old listening subset, `<source>_to_<target>/<system>.wav` (fold 0).

Every row of an `e2_maps*.csv` file is one (fold, source accent, target
accent, system, strength): absolute metric values. Differences to `identity`
are computed downstream, in `experiments/paper_assets.py`.
