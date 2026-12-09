"""Show detected epileptiform transients (bipolar montage) for one recording, for visual validation."""
import sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
sys.path.insert(0, os.path.dirname(__file__))
import features as F
from edf import EDF

def load(path):
    e = EDF(path)
    lab = [l.upper().replace('EEG ', '').split('-')[0].strip() for l in e.labels]
    idx = [lab.index(c.upper()) for c in F.STD]
    fs = e.fs[idx[0]]
    x = e.read(idx, F.T_SKIP, min(e.duration, F.T_SKIP + F.T_MAX))
    x = F.resample(x, fs)
    x = signal.sosfiltfilt(F._bp, x, axis=-1)
    x = x - x.mean(0, keepdims=True)
    xb = np.stack([x[F.STD.index(a)] - x[F.STD.index(b)] for a, b in F.BIPOLAR])
    return signal.sosfiltfilt(F._spk, xb, axis=-1)

path, out = sys.argv[1], sys.argv[2]
xb = load(path)
nep = xb.shape[1] // F.NE
sc = F.spike_scores(xb[:, :nep * F.NE].reshape(18, nep, F.NE).transpose(1, 0, 2).reshape(-1, F.NE)).reshape(nep, 18, -1)
ep = np.argsort(-sc[..., 2].sum(1))[:3]
fig, axs = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
for ax, e in zip(axs, ep):
    seg = xb[:, e * F.NE:(e + 1) * F.NE]
    t = np.arange(F.NE) / F.FS
    for k in range(18):
        ax.plot(t, seg[k] / 100 - k * 1.0, lw=0.6, color='C3' if sc[e, k, 2] else 'k')
    ax.set_yticks(-np.arange(18)); ax.set_yticklabels([f'{a}-{b}' for a, b in F.BIPOLAR], fontsize=7)
    ax.set_title(f'epoch {e} (t={F.T_SKIP + e * F.EPOCH:.0f}s): {int(sc[e, :, 2].sum())} detections >6')
    ax.set_xlabel('s')
fig.suptitle((sys.argv[3] if len(sys.argv) > 3 else os.path.basename(path)) + ' - red = derivation with detection (score>6); scale 100 uV/div')
fig.tight_layout(); fig.savefig(out, dpi=110)
