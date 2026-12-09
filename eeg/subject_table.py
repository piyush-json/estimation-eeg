"""Stage 2: reduce per-epoch statistics to one observation vector per recording.

Every number here is a deterministic function of that recording only (no labels used).
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from features import STD, MF_GAMMAS, NEO_GAMMAS, EPOCH, SPK_GAMMAS, BIPOLAR

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 40)}
PAIRS = [('Fp1', 'Fp2'), ('F7', 'F8'), ('F3', 'F4'), ('T3', 'T4'), ('C3', 'C4'),
         ('T5', 'T6'), ('P3', 'P4'), ('O1', 'O2')]
# How epoch-level values are reduced to one estimate per recording.
# median = minimum-absolute-error (ABS) estimate / Laplacian MLE, robust to artifact epochs;
# mean   = MMSE estimate / Gaussian MLE of the recording's true value.
AGG = {'median': np.median, 'mean': np.mean}[os.environ.get('AGG', 'median')]
POST = [STD.index(c) for c in ('P3', 'P4', 'O1', 'O2', 'Pz')]


def band_power(psd, f, lo, hi):
    m = (f >= lo) & (f < hi)
    return psd[..., m].sum(-1)


def subject_features(d):
    good = ~d['bad']
    if good.sum() < 10:
        good = np.ones_like(good)
    f = d['freqs']
    P = d['psd'][good].astype(np.float64)          # (E, C, F)
    tot = band_power(P, f, 1, 40)                   # (E, C)
    feat = {}
    Pm = P.mean(1)                                  # channel-mean PSD per epoch (E, F)
    totm = band_power(Pm, f, 1, 40)
    for b, (lo, hi) in BANDS.items():
        rel = band_power(Pm, f, lo, hi) / totm
        feat[f'rel_{b}'] = AGG(rel)
    feat['log_power'] = AGG(np.log10(totm))
    feat['theta_alpha'] = AGG(np.log(band_power(Pm, f, 4, 8) / band_power(Pm, f, 8, 13)))
    feat['slow_fast'] = AGG(np.log(band_power(Pm, f, 1, 8) / band_power(Pm, f, 8, 30)))
    # peak alpha frequency from posterior channels (average spectrum over epochs)
    pp = P[:, POST].mean((0, 1))
    m = (f >= 6) & (f <= 14)
    feat['peak_alpha_hz'] = f[m][np.argmax(pp[m])]
    # alpha peak prominence: alpha power over 1/f interpolation from flanks
    feat['alpha_prominence'] = np.log(pp[(f >= 8) & (f < 13)].mean() / np.sqrt(
        pp[(f >= 5) & (f < 7)].mean() * pp[(f >= 15) & (f < 20)].mean()))
    pn = Pm[:, (f >= 1) & (f <= 40)]
    pn = pn / pn.sum(1, keepdims=True)
    feat['spec_entropy'] = AGG(-(pn * np.log(pn)).sum(1) / np.log(pn.shape[1]))
    cs = np.cumsum(Pm, 1) / Pm.sum(1, keepdims=True)
    feat['sef90_hz'] = AGG(f[np.argmax(cs >= 0.9, axis=1)])
    # aperiodic 1/f exponent: log-log slope 2-7 & 15-40 Hz (avoids alpha peak)
    mm = ((f >= 2) & (f < 7)) | ((f >= 15) & (f <= 40))
    lp = np.log10(Pm.mean(0)[mm])
    feat['aperiodic_slope'] = np.polyfit(np.log10(f[mm]), lp, 1)[0]
    # temporal non-stationarity of power
    feat['power_cv'] = np.std(np.log(totm))
    # hemispheric asymmetry
    asym = []
    for a, b in PAIRS:
        ia, ib = STD.index(a), STD.index(b)
        asym.append(np.abs(np.log(tot[:, ia] / tot[:, ib])))
    asym = np.array(asym)                           # (pairs, E)
    feat['asym_mean'] = AGG(asym.mean(0))
    feat['asym_max'] = AGG(asym.max(0))
    for b in ('delta', 'theta'):
        lo, hi = BANDS[b]
        bp = band_power(P, f, lo, hi)
        r = [np.abs(np.log(bp[:, STD.index(a)] / bp[:, STD.index(c)])) for a, c in PAIRS]
        feat[f'asym_{b}_max'] = AGG(np.max(r, 0))
    # focal slowing: max over channels of relative delta+theta minus channel median
    rs = band_power(P, f, 1, 8) / tot
    feat['focal_slowing'] = AGG(rs.max(1) - np.median(rs, 1))

    # time-domain shape statistics (per epoch: mean & max across channels)
    ku = d['kurt'][good].astype(np.float64)
    sk = d['skew'][good].astype(np.float64)
    feat['kurt_med'] = AGG(ku.mean(1))
    feat['kurt_p95'] = np.percentile(ku.max(1), 95)
    feat['kurt_maxch_med'] = AGG(ku.max(1))
    feat['abs_skew'] = AGG(np.abs(sk).mean(1))
    feat['line_length'] = AGG(d['ll'][good].mean(1))
    feat['hjorth_mob'] = AGG(d['mob'][good].mean(1))
    feat['hjorth_comp'] = AGG(d['comp'][good].mean(1))
    feat['ptp_p95'] = np.log10(np.percentile(d['ptp'][good].max(1), 95))

    # transient (spike) detectors: events per channel-minute
    minutes = good.sum() * EPOCH / 60.0
    mf = d['mf'][good].astype(np.float64)           # (E, C, G)
    neo = d['neo'][good].astype(np.float64)
    for gi, g in enumerate(MF_GAMMAS):
        feat[f'mf_rate_g{int(g)}'] = np.log10(mf[..., gi].sum() / 19 / minutes + 1e-3)
        feat[f'mf_epochfrac_g{int(g)}'] = np.mean(mf[..., gi].sum(1) > 0)
        feat[f'mf_maxch_rate_g{int(g)}'] = np.log10(mf[..., gi].sum(0).max() / minutes + 1e-3)
    for gi, g in enumerate(NEO_GAMMAS):
        feat[f'neo_rate_g{int(g)}'] = np.log10(neo[..., gi].sum() / 19 / minutes + 1e-3)
    spk = d['spk'][good].astype(np.float64)          # (E, 18, 5)
    nb = spk.shape[1]
    for gi, g in enumerate(list(SPK_GAMMAS) + ['sw']):
        tag = f'g{int(g)}' if g != 'sw' else 'sw5'
        cnt = spk[..., gi]
        feat[f'spk_rate_{tag}'] = np.log10(cnt.sum() / nb / minutes + 1e-2)
        feat[f'spk_maxch_{tag}'] = np.log10(cnt.sum(0).max() / minutes + 1e-2)
        # spatially coherent events: >=2 derivations firing in the same epoch
        feat[f'spk_multich_{tag}'] = np.mean((cnt > 0).sum(1) >= 2)
    # spike counts excluding the fronto-polar derivations (blink contamination check)
    nofp = [i for i, (a, b) in enumerate(BIPOLAR) if 'Fp' not in a]
    feat['spk_rate_noFp_g5'] = np.log10(spk[:, nofp, 1].sum() / len(nofp) / minutes + 1e-2)
    sy = d['sync'][good].astype(np.float64)
    for i, b in enumerate(('broad', 'delta', 'theta', 'alpha', 'beta')):
        feat[f'sync_{b}'] = AGG(sy[:, i])
    feat['sync_delta_p95'] = np.percentile(sy[:, 1], 95)
    return feat


def build(feat_dir):
    rows, X = [], []
    for p in sorted(glob.glob(os.path.join(feat_dir, '*.npz'))):
        d = np.load(p)
        fe = subject_features(d)
        rows.append(dict(cls=str(d['cls']), name=str(d['name']), fs_orig=float(d['fs_orig']),
                         n_epochs=int(len(d['bad'])), n_bad=int(d['bad'].sum()), n_badch=int(len(d['badch']))))
        X.append(fe)
    names = list(X[0].keys())
    Xa = np.array([[x[k] for k in names] for x in X])
    return rows, names, Xa


if __name__ == '__main__':
    rows, names, X = build(sys.argv[1])
    y = np.array([r['cls'] == 'epileptic' for r in rows]).astype(int)
    np.savez(sys.argv[2], X=X, y=y, names=names, subj=[r['name'] for r in rows],
             fs_orig=[r['fs_orig'] for r in rows], n_bad=[r['n_bad'] for r in rows],
             n_epochs=[r['n_epochs'] for r in rows], n_badch=[r['n_badch'] for r in rows])
    print(X.shape, y.sum(), 'epileptic')
