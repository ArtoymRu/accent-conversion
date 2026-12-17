"""Audit the full log before producing any estimates."""
from contextlib import chdir
from tempfile import TemporaryDirectory
import json

import matplotlib.pyplot as plt
import numpy as np

from analyze import delta, interval, power, simulate
from sampled.run import ROOT, N, audit


def controls():
    with TemporaryDirectory() as tmp, chdir(tmp):
        simulate()
        from pathlib import Path
        assert Path('simulation.csv').read_bytes() == (ROOT.parent / 'simulation.csv').read_bytes()


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    controls()
    lines = (ROOT / 'raw.jsonl').read_text().splitlines(keepends=True)
    d, t, b, p = audit(lines)
    seconds = (json.loads(lines[-1])[-1] - json.loads(lines[0])[-1])/1e9
    assert seconds < 3600
    print('span', seconds)
    counts = np.bincount(d.astype(int), minlength=10)
    freq = counts[counts > 0]/N
    entropy = -freq @ np.log2(freq)
    print('counts, entropy, effective support, mode share', counts, entropy, 2**entropy, freq.max())
    b = b.astype(bool)
    x = np.column_stack([d == t, p])
    print('Pooled Wilson', interval(x[:, 0], 0))
    obs = delta(x, b)
    rng = np.random.default_rng(42)
    null = np.array([delta(x, rng.permutation(b)) for _ in range(9999)])
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout='constrained')
    colors = ['#00756d', '#ac4724']
    for k, title in enumerate(['Initial accuracy', 'Probability on future target']):
        y = x[:, k]
        ax, trace, hist = axes[k]
        errors, paths = [], []
        for j, mask in enumerate([b, ~b]):
            z = y[mask]
            ci = interval(z, k)
            print(title, ['true', 'neutral'][j], z.mean(), ci)
            errors.append(abs(ci-z.mean()))
            ax.errorbar(j, z.mean()*100, yerr=errors[-1][:, None]*100,
                        fmt='o', capsize=5, color=colors[j])
            paths.append(np.cumsum(y*mask)/np.maximum(1, mask.cumsum()))
        bounds = obs[k]+np.array([-1, 1])*np.hypot(errors[0], errors[1][::-1])
        pv = (1+(abs(null[:, k]) >= abs(obs[k])-1e-14).sum())/10000
        print('difference, CI, permutation p', obs[k], bounds, pv)
        ax.set(title=title, xticks=[0, 1], xticklabels=['True', 'Neutral'],
               xlim=(-.6, 1.6), ylabel='Mean (%) and 95% CI')
        ax.axhline(10, ls=':', color='gray')
        i = max(np.argmax(b), np.argmax(~b))
        trace.plot(np.arange(i+1, N+1), 100*(paths[0]-paths[1])[i:], lw=1, color=colors[0])
        trace.set_xscale('log')
        trace.axhline(0, color='gray', ls=':')
        trace.set(title='Running difference', xlabel='Trials completed (log scale)',
                  ylabel='True − neutral (pp)')
        hist.hist(null[:, k]*100, bins=35, color='#91b6c9')
        hist.axvline(obs[k]*100, color=colors[1], label=f'Observed (p = {pv:.4f})')
        hist.legend(frameon=False, fontsize=8)
        hist.set(title='Randomized labels', xlabel='True − neutral (pp)', ylabel='Draws')
    fig.suptitle(f'SmolLM2 · {N:,} sampled trials', fontsize=15)
    fig.savefig(ROOT / 'experiment.png', dpi=300)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    ax.bar(range(10), counts/N*100, color=colors[0])
    ax.set(title='Sampled predictions', xticks=range(10), xlabel='Digit', ylabel='Share (%)')
    gap = np.linspace(0, .03, 301)
    curve = power(N, gap)
    print('power 0.5,1,2 pp; 80% gap', power(N, np.array([.005, .01, .02])), gap[curve >= .8][0])
    bx.plot(gap*100, curve*100, color=colors[0], lw=2)
    bx.axhline(80, ls=':', color='gray')
    bx.set(title='Approximate power · balanced arms', xlabel='Gain over 10% neutral accuracy (pp)',
           ylabel='Power (%)', ylim=(0, 102))
    fig.savefig(ROOT / 'design.png', dpi=300)


if __name__ == '__main__':
    main()
