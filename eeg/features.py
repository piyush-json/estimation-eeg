"""Stage 1: preprocessing + per-epoch statistics for every recording.

For each EDF:
  * pick the 19 standard 10-20 channels
  * take a fixed analysis window [T_SKIP, T_SKIP + T_MAX) seconds (same for every file,
    so recording length cannot leak into the decision)
  * resample to a common 125 Hz (removes the sampling-rate / acquisition-system cue)
  * 0.5-40 Hz zero-phase Butterworth band-pass, common-average re-reference
  * cut into 4 s epochs, flag artifact epochs (flat or > 500 uV p-p)
  * per epoch, per channel store:
        - Welch periodogram, 0.5 Hz bins, 0.5..40 Hz (3 x 2 s segments, 50% overlap)
        - variance, line length, skewness, kurtosis, Hjorth mobility / complexity
        - matched-filter (GLRT/CFAR) spike-event counts at several thresholds
        - Teager (nonlinear energy operator) event counts at several thresholds
Output: one .npz per recording in OUT_DIR.
No learning happens here: all of it is fixed signal processing.
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import signal, stats

sys.path.insert(0, os.path.dirname(__file__))
from edf import EDF

STD = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4',
       'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
NEIGH = {'Fp1': ['Fp2', 'F7', 'F3'], 'Fp2': ['Fp1', 'F4', 'F8'], 'F7': ['Fp1', 'F3', 'T3'],
         'F3': ['Fp1', 'F7', 'Fz', 'C3'], 'Fz': ['F3', 'F4', 'Cz'], 'F4': ['Fp2', 'Fz', 'F8', 'C4'],
         'F8': ['Fp2', 'F4', 'T4'], 'T3': ['F7', 'C3', 'T5'], 'C3': ['F3', 'T3', 'Cz', 'P3'],
         'Cz': ['Fz', 'C3', 'C4', 'Pz'], 'C4': ['F4', 'Cz', 'T4', 'P4'], 'T4': ['F8', 'C4', 'T6'],
         'T5': ['T3', 'P3', 'O1'], 'P3': ['C3', 'T5', 'Pz', 'O1'], 'Pz': ['Cz', 'P3', 'P4'],
         'P4': ['C4', 'Pz', 'T6', 'O2'], 'T6': ['T4', 'P4', 'O2'], 'O1': ['T5', 'P3', 'O2'],
         'O2': ['O1', 'P4', 'T6']}
FS = 125.0
T_SKIP = 60.0          # skip electrode-settling first minute
T_MAX = 20 * 60.0      # analyse at most 20 min per recording
EPOCH = 4.0
NE = int(EPOCH * FS)   # 500 samples
NSEG = 250             # Welch segment (2 s -> 0.5 Hz resolution)
FBINS = slice(1, 81)   # 0.5 .. 40.0 Hz
MF_GAMMAS = np.array([4.0, 5.0, 6.0, 7.0])   # |z| thresholds (Gaussian PFA 6e-5 .. 2.6e-12)
NEO_GAMMAS = np.array([10.0, 20.0, 40.0, 80.0])  # multiples of the median NEO
REFRACT = int(0.25 * FS)

_bp = signal.butter(4, [0.5, 40.0], btype='bandpass', fs=FS, output='sos')
_sp = signal.butter(4, [3.0, 30.0], btype='bandpass', fs=FS, output='sos')  # spike band


def spike_template():
    """Sharp-and-slow-wave complex: 70 ms triangular spike + 200 ms slow wave."""
    n1 = int(round(0.070 * FS)) | 1
    n2 = int(round(0.200 * FS))
    spike = -np.concatenate([np.linspace(0, 1, n1 // 2 + 1), np.linspace(1, 0, n1 // 2 + 1)[1:]])
    slow = 0.35 * np.sin(np.pi * np.arange(n2) / n2)
    t = np.concatenate([spike, slow])
    t -= t.mean()
    return t / np.linalg.norm(t)


TEMPLATE = spike_template()

BIPOLAR = [('Fp1', 'F7'), ('F7', 'T3'), ('T3', 'T5'), ('T5', 'O1'),
           ('Fp2', 'F8'), ('F8', 'T4'), ('T4', 'T6'), ('T6', 'O2'),
           ('Fp1', 'F3'), ('F3', 'C3'), ('C3', 'P3'), ('P3', 'O1'),
           ('Fp2', 'F4'), ('F4', 'C4'), ('C4', 'P4'), ('P4', 'O2'),
           ('Fz', 'Cz'), ('Cz', 'Pz')]
_spk = signal.butter(4, [1.0, 35.0], btype='bandpass', fs=FS, output='sos')
_syn = tuple(signal.butter(4, b, btype='bandpass', fs=FS, output='sos')
             for b in ([1, 4], [4, 8], [8, 13], [13, 30]))
SPK_GAMMAS = np.array([4.0, 5.0, 6.0, 8.0])


def spike_scores(xb):
    """Rule-based (morphological) epileptiform-transient detector.

    For each local extremum: amplitude test (|x| / robust sigma), slope test (|dx| / robust
    sigma of dx), duration test (half-amplitude width 16-64 ms, i.e. a *sharp* transient,
    which rejects eye blinks and slow waves), and an after-going slow wave test.
    Channel-epochs with too many candidates (muscle / rhythmic artifact) are zeroed.
    Returns counts per row: [score>4, >5, >6, >8, score>5 with after-going slow wave].
    """
    out = np.zeros((xb.shape[0], len(SPK_GAMMAS) + 1), dtype=np.int16)
    n = xb.shape[1]
    sig = 1.4826 * np.median(np.abs(xb - np.median(xb, 1, keepdims=True)), 1) + 1e-9
    dx = np.diff(xb, axis=1)
    sigd = 1.4826 * np.median(np.abs(dx), 1) + 1e-9
    a = np.abs(xb) / sig[:, None]
    # local maxima of |x| above 3 sigma
    loc = (a[:, 1:-1] > a[:, :-2]) & (a[:, 1:-1] >= a[:, 2:]) & (a[:, 1:-1] > 3.0)
    rows, cols = np.nonzero(loc)
    cols = cols + 1
    if rows.size == 0:
        return out
    ncand = np.bincount(rows, minlength=xb.shape[0])
    for r, c in zip(rows, cols):
        if ncand[r] > 8:          # > 2 candidates/s: muscle or rhythmic artifact
            continue
        v = xb[r]
        s = np.sign(v[c])
        pk = s * v[c]
        half = 0.5 * pk
        lft = c
        while lft > 0 and s * v[lft] > half and c - lft < 12:
            lft -= 1
        rgt = c
        while rgt < n - 1 and s * v[rgt] > half and rgt - c < 12:
            rgt += 1
        width = (rgt - lft) / FS
        if not (0.016 <= width <= 0.064):
            continue
        lo, hi = max(c - 3, 0), min(c + 3, n - 2)
        slope = np.abs(dx[r, lo:hi]).max() / sigd[r]
        score = min(pk / sig[r], slope)
        for gi, g in enumerate(SPK_GAMMAS):
            if score > g:
                out[r, gi] += 1
        w0, w1 = c + int(0.10 * FS), c + int(0.30 * FS)
        if score > 5 and w1 < n and -s * v[w0:w1].mean() / sig[r] > 1.0:
            out[r, -1] += 1
    return out


def resample(x, fs):
    if abs(fs - FS) < 1e-6:
        return x
    from fractions import Fraction
    fr = Fraction(FS / fs).limit_denominator(1000)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=-1)


def count_events(z, gammas):
    """Count separated threshold crossings of |z| (one event per REFRACT window)."""
    a = np.abs(z)
    out = np.zeros((z.shape[0], len(gammas)), dtype=np.int16)
    for gi, g in enumerate(gammas):
        for c in range(z.shape[0]):
            idx = np.flatnonzero(a[c] > g)
            if idx.size == 0:
                continue
            out[c, gi] = 1 + np.count_nonzero(np.diff(idx) > REFRACT)
    return out


def process(args):
    cls, path, out_dir = args
    name = os.path.basename(path)[:-4]
    out = os.path.join(out_dir, f"{cls}__{name}.npz")
    if os.path.exists(out):
        return out, "cached"
    e = EDF(path)
    lab = [l.upper().replace('EEG ', '').split('-')[0].strip() for l in e.labels]
    idx = [lab.index(c.upper()) for c in STD]
    fs = e.fs[idx[0]]
    t0 = min(T_SKIP, max(0.0, e.duration - 60.0))
    t1 = min(e.duration, t0 + T_MAX)
    if t1 - t0 < 120:
        return out, "too short"
    x = e.read(idx, t0, t1)
    x = resample(x, fs)
    x = signal.sosfiltfilt(_bp, x, axis=-1)
    # bad-electrode detection: robust amplitude far from the montage median -> replace by
    # the mean of its 10-20 neighbours (before re-referencing, so it cannot leak into CAR)
    amp = np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1)
    ref = np.median(amp)
    badch = np.flatnonzero((amp > 4 * ref) | (amp < 0.15 * ref))
    good = [c for c in range(19) if c not in set(badch)]
    for c in badch:
        nb = [STD.index(n) for n in NEIGH[STD[c]] if STD.index(n) in good]
        x[c] = x[nb].mean(0) if nb else x[good].mean(0)
    x = x - x.mean(axis=0, keepdims=True)  # common average reference
    nep = x.shape[1] // NE
    x = x[:, :nep * NE].reshape(19, nep, NE).transpose(1, 0, 2)  # (E, C, N)

    ptp = x.max(-1) - x.min(-1)
    sd = x.std(-1)
    bad = (ptp > 500).any(1) | (sd < 0.5).any(1)

    f, P = signal.welch(x, fs=FS, nperseg=NSEG, noverlap=NSEG // 2, axis=-1, detrend='constant')
    P = P[..., FBINS].astype(np.float32)

    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    var0, var1, var2 = x.var(-1), d1.var(-1), d2.var(-1)
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / mob
    ll = np.abs(d1).sum(-1) / (x.shape[-1] * np.sqrt(var0))  # scale-free line length
    sk = stats.skew(x, axis=-1)
    ku = stats.kurtosis(x, axis=-1)

    # matched filter (GLRT for known shape, unknown amplitude & delay) with CFAR scaling
    xs = signal.sosfiltfilt(_sp, x.reshape(-1, NE), axis=-1)
    y = signal.fftconvolve(xs, TEMPLATE[::-1][None, :], mode='same', axes=-1)
    s = 1.4826 * np.median(np.abs(y - np.median(y, -1, keepdims=True)), -1, keepdims=True) + 1e-9
    mf = count_events(y / s, MF_GAMMAS).reshape(nep, 19, -1)

    # Teager-Kaiser nonlinear energy operator
    psi = xs[:, 1:-1] ** 2 - xs[:, :-2] * xs[:, 2:]
    psi = psi / (np.median(np.abs(psi), -1, keepdims=True) + 1e-9)
    neo = count_events(psi, NEO_GAMMAS).reshape(nep, 19, -1)

    # --- morphological spike detector on the longitudinal bipolar ("double banana") montage
    xb = np.stack([x[:, STD.index(a)] - x[:, STD.index(b)] for a, b in BIPOLAR], 1)  # (E, 18, N)
    xb = signal.sosfiltfilt(_spk, xb.reshape(-1, NE), axis=-1)
    sp = spike_scores(xb).reshape(nep, len(BIPOLAR), -1)

    # --- inter-channel synchrony: mean |corr| over channel pairs, broadband and per band
    iu = np.triu_indices(19, 1)
    sync = []
    for sos in (None,) + _syn:
        z = x if sos is None else signal.sosfiltfilt(sos, x.reshape(-1, NE), axis=-1).reshape(x.shape)
        z = z - z.mean(-1, keepdims=True)
        z = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-9)
        r = np.einsum('ecn,edn->ecd', z, z)
        sync.append(np.abs(r[:, iu[0], iu[1]]).mean(-1))
    sync = np.stack(sync, -1)  # (E, 5): broad, delta, theta, alpha, beta

    np.savez_compressed(out, cls=cls, name=name, fs_orig=fs, t0=t0, t1=t1, freqs=f[FBINS], badch=badch,
                        spk=sp, sync=sync.astype(np.float32),
                        bad=bad, ptp=ptp.astype(np.float32), psd=P,
                        var=var0.astype(np.float32), mob=mob.astype(np.float32),
                        comp=comp.astype(np.float32), ll=ll.astype(np.float32),
                        skew=sk.astype(np.float32), kurt=ku.astype(np.float32), mf=mf, neo=neo)
    return out, f"{nep} epochs, {bad.sum()} bad"


if __name__ == "__main__":
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for cls in ("healthy", "epileptic"):
        for fn in sorted(os.listdir(os.path.join(root, cls))):
            if fn.lower().endswith(".edf"):
                jobs.append((cls, os.path.join(root, cls, fn), out_dir))
    if len(sys.argv) > 3:
        jobs = jobs[:int(sys.argv[3])]
    t = time.time()
    with Pool(int(os.environ.get("NPROC", 8))) as pool:
        for i, (o, msg) in enumerate(pool.imap_unordered(process, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {os.path.basename(o)}: {msg}  ({time.time() - t:.0f}s)", flush=True)
