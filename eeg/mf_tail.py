"""Model check for the CFAR matched-filter spike detector: Gaussian-theory false-alarm
probability 2Q(gamma) versus the empirical exceedance probability on healthy EEG (H0)
and on epileptic EEG (H1)."""
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
import features as F
from edf import EDF

root, out = sys.argv[1], sys.argv[2]
G = np.linspace(0, 10, 101)
res = {}
for cls in ('healthy', 'epileptic'):
    files = sorted(glob.glob(os.path.join(root, cls, '*.edf')))[::5][:20]
    ex = np.zeros_like(G); tot = 0
    for p in files:
        e = EDF(p)
        if e.duration < 400: continue
        lab = [l.upper().replace('EEG ', '').split('-')[0].strip() for l in e.labels]
        idx = [lab.index(c.upper()) for c in F.STD]
        x = F.resample(e.read(idx, 60, 360), e.fs[idx[0]])
        x = signal.sosfiltfilt(F._bp, x, axis=-1); x -= x.mean(0)
        nep = x.shape[1] // F.NE
        x = x[:, :nep * F.NE].reshape(19, nep, F.NE).transpose(1, 0, 2).reshape(-1, F.NE)
        xs = signal.sosfiltfilt(F._sp, x, axis=-1)
        yv = signal.fftconvolve(xs, F.TEMPLATE[::-1][None], mode='same', axes=-1)
        s = 1.4826 * np.median(np.abs(yv - np.median(yv, -1, keepdims=True)), -1, keepdims=True)
        z = np.abs(yv / s).ravel()
        ex += (z[None] > G[:, None]).sum(1); tot += z.size
    res[cls] = ex / tot
th = 2 * norm.sf(G)
fig, ax = plt.subplots(figsize=(5.8, 3.8))
ax.semilogy(G, th, 'k--', label='Gaussian H0 theory  P_FA = 2Q(gamma)')
ax.semilogy(G, res['healthy'], color='#2b6cb0', label='empirical, healthy EEG')
ax.semilogy(G, res['epileptic'], color='#c53030', label='empirical, epileptic EEG')
ax.set_ylim(1e-8, 1.2); ax.set_xlabel('CFAR threshold gamma on |z|'); ax.set_ylabel('P(|z| > gamma) per sample')
ax.set_title('Matched-filter detector: heavy tails break the Gaussian NP threshold')
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(out, 'figs', 'mf_tail.png'))
summ = {}
for g in (4, 5, 6, 7):
    i = int(round(g * 10))
    summ[f'gamma={g}'] = dict(theory=float(th[i]), healthy=float(res['healthy'][i]), epileptic=float(res['epileptic'][i]),
                              ratio_healthy_over_theory=float(res['healthy'][i] / th[i]))
for target in (1e-4, 1e-5):
    summ[f'gamma_for_PFA={target:g}'] = dict(gaussian=float(norm.isf(target / 2)),
                                             empirical_healthy=(float(G[np.argmax(res['healthy'] <= target)]) if (res['healthy'] <= target).any() else '>10 (never reached)'))
json.dump(summ, open(os.path.join(out, 'mf_tail.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
