# Exploratory provenance

These files preserve the original measurements before the stricter capture protocol. Exact start/end timestamps for individual pre-instrumentation processes were not collected. The filesystem timestamps below are log creation and last modification (UTC), not substitutes for process start/end. The live command lines were:

```bash
python -m src.corpus
SNAPSHOTS=/tmp/verified HF_HOME=/tmp/hfcache bash extract.sh smoke pilot > /tmp/infer 2>&1
bash /tmp/pipeline.sh >/tmp/process 2>&1
OPENBLAS_NUM_THREADS=1 python -m src.environment
OPENBLAS_NUM_THREADS=1 python -m unittest -v > /tmp/retest 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache
python -m src.controls pilot && python -m src.visualize pilot >/tmp/figlog 2>&1
```

- The first corpus run used only matched IDs. After inspecting transcript variants, the script was amended to require identical transcripts, then executed again. Original corpus console output was not retained as a file. Only the latter panel was used in inference.
- /tmp/infer → ../inference_pilot.txt. The original smoke/pilot runner started with HEAD fd4389a21a5777d7f581a631652c468a852e0923 and pending code, committed as 1ff2172dfc49ff75282345f91421419d8d43f68f. The shell log records new row counts and elapsed seconds for each model. Old forward-time projections are part of that historical record only. Do not use projections as observations.
- /tmp/pipeline.sh is preserved here. Its combined /tmp/process output is ../analysis.txt for the first pilot. Pilot analysis started with pending code later committed as aae0c3c and 620575d. The original controller was suspended during its child extract.sh extended and retired after that child finished. Its remaining commands for extension analysis and scale were superseded by trace.sh. The extension log is extended_combined.txt. HEAD at extended extraction start was 1ff2172. Formatting changed in 344bed8. Later instrumentation in 3156ab0 added smoke timing capture and exact cache checks. It did not change inference math.
- /tmp/figlog → plot_combined.txt. /tmp/retest → ../tests.txt. The original test and pilot figure commands had no wall-time recording beyond their own output. Standard error was merged into standard output for the redirected commands. There is no way to separate those streams retroactively.
- These are historical, exploratory records. See ../runs for the controlled reruns. The new benchmark repeats the ten real recordings and compares every saved array to cache. Main estimates are recomputed from the frozen feature files. The extraction cache was intentionally reused. The original package installation and diagnostics were setup tasks, not experiments.
