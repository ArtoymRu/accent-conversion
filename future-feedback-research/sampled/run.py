"""Run from future-feedback-research via python -m sampled.run."""
import json
import secrets
import signal
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from collect import follow, model, prompt, save

ROOT = Path(__file__).resolve().parent
N = 20_000
GRID = 2**53


def categorical(p, u):
    assert len(p) == 10 and np.isfinite(p).all() and min(p) >= 0
    assert abs(sum(p) - 1) < 1e-12 and type(u) is int and 0 <= u < GRID
    cdf = np.cumsum(p)
    return int(np.searchsorted(cdf / cdf[-1], u / GRID, side="right"))


def trial(i, f, predict, run, sample=secrets.randbits,
          target=secrets.randbelow, assign=secrets.randbelow):
    p = predict(i)
    u = sample(53)
    d = categorical(p, u)
    h = save(f, [i, p, u, d, time.monotonic_ns()])
    save(f, [h, time.monotonic_ns()])
    t = target(10)
    when = time.monotonic_ns()
    b = assign(2)
    start = time.monotonic_ns()
    out = run(prompt(i) + follow(d, t, b))
    assert np.isfinite(out).all()
    save(f, [t, when, b, start, sha256(out.tobytes()).hexdigest(), time.monotonic_ns()])


def audit(lines, n=N):
    assert len(lines) == 3*n
    rows = []
    last = 0
    for i in range(n):
        a, c, r = lines[3*i:3*i+3]
        j, p, u, d, stamp = json.loads(a)
        h, committed = json.loads(c)
        t, when, b, start, digest, end = json.loads(r)
        assert j == i and h == sha256(a.encode()).hexdigest()
        assert last < stamp < committed < when < start < end
        assert type(d) is int and d == categorical(p, u) and p[d] > 0
        assert type(t) is int and t in range(10)
        assert type(b) is int and b in (0, 1)
        assert len(bytes.fromhex(digest)) == 32
        rows.append((d, t, b, p[t]))
        last = end
    return np.array(rows).T


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    signal.alarm(3600)
    predict, run = model()
    with (ROOT / "raw.jsonl").open("x") as f:
        for i in range(N):
            trial(i, f, predict, run)
