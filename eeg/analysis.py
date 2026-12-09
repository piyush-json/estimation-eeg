"""Stage 3: all detection experiments, metrics and figures.

Run:  python3 eeg/analysis.py results/
"""
import csv
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
import detect as D
import families as Fm

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
FIG = os.path.join(OUT, 'figs')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 120})
CH, CE = '#2b6cb0', '#c53030'
M = {}

d, X, y, names = Fm.load(os.path.join(OUT, 'subjects.npz'))
fs = d['fs_orig']
sys125 = fs == 125
subj = d['subj']
n = len(y)
M['n_recordings'] = dict(total=int(n), healthy=int((y == 0).sum()), epileptic=int(y.sum()))
M['system'] = {('healthy' if c == 0 else 'epileptic'): dict(Counter(map(lambda v: f'{v:g} Hz', fs[y == c])))
               for c in (0, 1)}

# --------------------------------------------------------------- 1. univariate screening
rows = []
for j, nm in enumerate(names):
    x = X[:, j]
    x0, x1 = x[y == 0], x[y == 1]
    a = D.auc(x, y)
    ci = D.auc_ci(x, y, B=500, seed=j)
    s_lrt, _ = D.loso(x[:, None], y)
    fam = [f for f, l in Fm.FAMILIES.items() if nm in l]
    rows.append(dict(feature=nm, family=fam[0] if fam else '-',
                     mean_H=x0.mean(), sd_H=x0.std(), mean_E=x1.mean(), sd_E=x1.std(),
                     deflection_d2=(x1.mean() - x0.mean()) ** 2 / x0.var(),
                     J=D.j_divergence(x0, x1),
                     auc_threshold=a, auc_lo=ci[0], auc_hi=ci[1],
                     auc_gauss_theory=norm.cdf(abs(x1.mean() - x0.mean()) / np.sqrt(x0.var() + x1.var())),
                     auc_lrt_loso=D.auc(s_lrt, y),
                     auc_within_125Hz=D.auc(x[sys125], y[sys125]),
                     system_auc_in_E=D.auc(x[y == 1], (~sys125[y == 1]).astype(int))))
rows.sort(key=lambda r: -abs(r['auc_threshold'] - 0.5))
with open(os.path.join(OUT, 'univariate.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
M['univariate_top'] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows[:15]]

# histograms of the 8 strongest single statistics with their Gaussian (MLE) fits
fig, axs = plt.subplots(2, 4, figsize=(13, 5.6))
for ax, r in zip(axs.ravel(), rows[:8]):
    j = names.index(r['feature'])
    x = X[:, j]
    bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 22)
    for c, col, lab in ((0, CH, 'healthy H0'), (1, CE, 'epileptic H1')):
        xc = x[y == c]
        ax.hist(xc, bins=bins, density=True, alpha=0.35, color=col, label=lab)
        t = np.linspace(bins[0], bins[-1], 200)
        ax.plot(t, norm.pdf(t, xc.mean(), xc.std()), color=col, lw=1.6)
    ax.set_title(f"{r['feature']}\nAUC={r['auc_threshold']:.2f}, J={r['J']:.2f}", fontsize=8.5)
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle('Class-conditional densities p(T|H0), p(T|H1) of the strongest subject-level statistics (histogram + Gaussian MLE fit)')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'densities.png')); plt.close(fig)

# --------------------------------------------------------------- 2. family LRTs + fusion
CFG = {'background': 8, 'transient': 3, 'network': 8}
fam_scores, sel_freq = {}, {}
for fam, k in CFG.items():
    idx = [names.index(f) for f in Fm.FAMILIES[fam]]
    s, chosen = D.loso(X[:, idx], y, k=k)
    fam_scores[fam] = s
    sel_freq[fam] = Counter(Fm.FAMILIES[fam][c] for ch in chosen for c in ch)
fused = sum(fam_scores.values())
all_idx = [names.index(f) for f in sum(Fm.FAMILIES.values(), [])]
joint, _ = D.loso(X[:, all_idx], y, k=12)
kde_all, _ = D.loso(X[:, all_idx], y, k=8, method='kde')
diag_all, _ = D.loso(X[:, all_idx], y, k=12, diag=True)
lin_all, _ = D.loso(X[:, all_idx], y, k=12, shared=True)

det = {f'{k} family (k={CFG[k]})': v for k, v in fam_scores.items()}
det['FUSED: sum of family LLRs'] = fused
det['joint Gaussian LRT (k=12)'] = joint
det['joint, diagonal cov (naive-Bayes, k=12)'] = diag_all
det['joint, shared cov (linear LRT, k=12)'] = lin_all
det['KDE naive-Bayes LRT (k=8)'] = kde_all
# acquisition-system "detector" (a confound, *not* used): LRT on the binary system indicator
p_e = (~sys125[y == 1]).mean(); p_h = (~sys125[y == 0]).mean()
sys_llr = np.where(sys125, np.log((1 - p_e) / (1 - p_h)), np.log(p_e / p_h))
det['[confound baseline] sampling-rate only'] = sys_llr
M['detectors'] = {}
for k, s in det.items():
    ci = D.auc_ci(s, y, B=2000)
    M['detectors'][k] = dict(auc=round(D.auc(s, y), 3), ci=[round(ci[0], 3), round(ci[1], 3)],
                             pd_at_pfa_0p1=round(D.pd_at_pfa(s, y, 0.1), 3),
                             pd_at_pfa_0p2=round(D.pd_at_pfa(s, y, 0.2), 3))
M['family_llr_correlation'] = np.corrcoef([fam_scores[f] for f in CFG]).round(3).tolist()
M['selection_frequency'] = {f: {k: round(v / n, 2) for k, v in c.most_common(12)} for f, c in sel_freq.items()}

# k-sensitivity (selection redone in every fold)
ks = [1, 2, 3, 4, 6, 8, 10, 12, 15]
ksens = {}
for fam in CFG:
    idx = [names.index(f) for f in Fm.FAMILIES[fam]]
    ksens[fam] = [D.auc(D.loso(X[:, idx], y, k=k)[0], y) if k <= len(idx) else np.nan for k in ks]
M['k_sensitivity'] = {f: [None if np.isnan(v) else round(v, 3) for v in a] for f, a in ksens.items()}
M['k_values'] = ks

# --------------------------------------------------------------- 3. decision rules on the fused LLR
rules = {}
p1 = 0.5
rules['ML / MAP (eta=1, equal priors, min Pe)'] = D.evaluate_rule(fused, y, 0.0)
rules['Bayes, C_miss=5, C_FA=1'] = D.evaluate_rule(fused, y, D.bayes_threshold(p1, c10=1, c01=5))
rules['Bayes, priors p1=0.1 (clinic prevalence)'] = D.evaluate_rule(fused, y, D.bayes_threshold(0.1))
for a in (0.05, 0.10, 0.20):
    # NP threshold for recording i is set from the *other* healthy recordings' H0 scores
    dec = np.zeros(n, bool)
    for i in range(n):
        h0 = fused[(y == 0) & (np.arange(n) != i)]
        dec[i] = fused[i] > D.np_threshold(h0, a)
    tp = (dec & (y == 1)).sum(); tn = (~dec & (y == 0)).sum()
    rules[f'Neyman-Pearson, alpha={a}'] = dict(acc=tp / n + 0 + tn / n, sens=tp / y.sum(), spec=tn / (n - y.sum()),
                                              pfa=1 - tn / (n - y.sum()), pd=tp / y.sum())
for cm in (1, 3):
    dec = np.zeros(n, bool)
    for i in range(n):
        tr = np.arange(n) != i
        dec[i] = fused[i] > D.minimax_threshold(fused[tr], y[tr], cf=1, cm=cm)
    tp = (dec & (y == 1)).sum(); tn = (~dec & (y == 0)).sum()
    rules[f'Minimax (equalizer), C_M={cm}, C_F=1'] = dict(acc=(tp + tn) / n, sens=tp / y.sum(), spec=tn / (n - y.sum()),
                                                          pfa=1 - tn / (n - y.sum()), pd=tp / y.sum())
M['decision_rules'] = {k: {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in rules.items()}

# plug-in LLRs are over-confident: compare theory eta=1 with the empirical min-Pe threshold
pf, pd, thr = D.roc(fused, y)
acc = 0.5 * (1 - pf) + 0.5 * pd
M['oracle_best_threshold_acc (optimistic, not a valid estimate)'] = round(float(acc.max()), 3)

# MAP with reject: accuracy vs. coverage. Use a 2nd-stage LRT on the fused score
# (Gaussian fits of log-|score| are poor -> use KDE of the score under each hypothesis)
cal = np.zeros(n)
for i in range(n):
    tr = np.arange(n) != i
    cal[i] = D.KDE1(fused[tr & (y == 1)]).logpdf(fused[i])[0] - D.KDE1(fused[tr & (y == 0)]).logpdf(fused[i])[0]
M['calibrated_fused_auc'] = round(D.auc(cal, y), 3)
rej = [D.map_with_reject(cal, y, 0.5, a) for a in np.linspace(0.05, 0.5, 19)]
M['map_with_reject'] = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rej]

# ROC figure
fig, ax = plt.subplots(1, 2, figsize=(11.5, 5))
cols = ['#718096', '#dd6b20', '#38a169', '#1a202c']
for (k, s), c in zip([(k, det[k]) for k in list(det)[:4]], cols):
    pf, pd, _ = D.roc(s, y)
    ax[0].plot(pf, pd, color=c, lw=2.2 if 'FUSED' in k else 1.3, label=f"{k}  AUC={D.auc(s, y):.3f}")
pf, pd, _ = D.roc(sys_llr, y)
ax[0].plot(pf, pd, ':', color='#805ad5', lw=1.2, label=f'[confound] sampling rate only  AUC={D.auc(sys_llr, y):.3f}')
ax[0].plot([0, 1], [0, 1], color='#cbd5e0', lw=0.8)
for k, mk in (('ML / MAP (eta=1, equal priors, min Pe)', 'o'), ('Bayes, C_miss=5, C_FA=1', 's'),
              ('Neyman-Pearson, alpha=0.1', '^'), ('Minimax (equalizer), C_M=1, C_F=1', 'D')):
    r = rules[k]
    ax[0].plot(r['pfa'], r['pd'], mk, color='k', ms=6, mfc='white', label=k)
ax[0].set_xlabel('P_FA (healthy flagged)'); ax[0].set_ylabel('P_D (epileptic detected)')
ax[0].set_title('LOSO ROC of the recording-level detectors')
ax[0].legend(fontsize=6.5, frameon=False, loc='lower right')
ax[1].plot([r['coverage'] for r in rej], [r['acc_decided'] for r in rej], 'o-', color='k', ms=3)
ax[1].set_xlabel('fraction of recordings decided (1 - erasure rate)')
ax[1].set_ylabel('accuracy on decided recordings')
ax[1].set_title('MAP with reject option: decide only if P(H_k|R) > 1 - alpha')
ax[1].invert_xaxis()
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'roc.png')); plt.close(fig)

# fused-score densities
fig, ax = plt.subplots(figsize=(6, 3.4))
b = np.linspace(np.percentile(fused, 1), np.percentile(fused, 99), 30)
ax.hist(fused[y == 0], b, alpha=0.5, color=CH, label='healthy', density=True)
ax.hist(fused[y == 1], b, alpha=0.5, color=CE, label='epileptic', density=True)
ax.axvline(0, color='k', lw=1, ls='--', label='ln eta = 0 (ML)')
ax.set_xlabel('fused log-likelihood ratio  ln Lambda(R)  (LOSO)'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fused_llr.png')); plt.close(fig)

# k sensitivity figure
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for (fam, a), c in zip(ksens.items(), cols):
    ax.plot(ks, a, 'o-', color=c, label=fam, ms=3)
ax.set_xlabel('k = number of statistics in the Gaussian LRT (chosen by J-divergence inside each fold)')
ax.set_ylabel('LOSO AUC'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'k_sensitivity.png')); plt.close(fig)

# --------------------------------------------------------------- 4. confound control
# (a) re-run the whole fused pipeline using ONLY 125-Hz-system recordings
m = sys125
fs125 = {}
for fam, k in CFG.items():
    idx = [names.index(f) for f in Fm.FAMILIES[fam]]
    fs125[fam] = D.loso(X[m][:, idx], y[m], k=k)[0]
f125 = sum(fs125.values())
ci = D.auc_ci(f125, y[m])
M['within_125Hz_only'] = dict(n_healthy=int((y[m] == 0).sum()), n_epileptic=int(y[m].sum()),
                              fused_auc=round(D.auc(f125, y[m]), 3), ci=[round(ci[0], 3), round(ci[1], 3)],
                              family_auc={f: round(D.auc(s, y[m]), 3) for f, s in fs125.items()},
                              ml_rule=D.evaluate_rule(f125, y[m], 0.0))
# (b) does the fused score separate systems *within* a class?  (want ~0.5)
M['fused_score_system_auc_within_epileptic'] = round(D.auc(fused[y == 1], (~sys125[y == 1]).astype(int)), 3)
M['fused_score_system_auc_within_healthy'] = round(D.auc(fused[y == 0], (~sys125[y == 0]).astype(int)), 3)
# (c) evaluated only on 125-Hz recordings but with densities from all recordings
M['fused_auc_restricted_to_125Hz_test'] = round(D.auc(fused[m], y[m]), 3)

# --------------------------------------------------------------- 5. Whittle (spectral Gaussian-process) LRT
files = sorted(glob.glob(os.path.join(OUT, 'feat', '*.npz')))
key = {str(s): i for i, s in enumerate(subj)}
Ishape = [None] * n
for p in files:
    z = np.load(p)
    if str(z['name']) not in key:
        continue
    g = ~z['bad']
    P = z['psd'][g][:, :, 1:60].astype(np.float64)          # 1..30 Hz
    Ishape[key[str(z['name'])]] = P / P.sum(-1, keepdims=True)
Msub = np.array([I.mean(0) for I in Ishape])
wh = np.zeros(n)
for i in range(n):
    tr = np.arange(n) != i
    S0, S1 = Msub[tr & (y == 0)].mean(0), Msub[tr & (y == 1)].mean(0)
    wh[i] = (np.log(S0 / S1)[None] + Ishape[i] * (1 / S0 - 1 / S1)[None]).sum((1, 2)).mean()
M['whittle_lrt_auc'] = round(D.auc(wh, y), 3)
freqs = np.load(files[0])['freqs'][1:60]
fig, ax = plt.subplots(figsize=(6, 3.6))
for c, col, lab in ((0, CH, 'healthy'), (1, CE, 'epileptic')):
    L = np.log10(Msub[y == c].mean(1))
    mu, sd = L.mean(0), L.std(0)
    ax.plot(freqs, mu, color=col, label=lab)
    ax.fill_between(freqs, mu - sd, mu + sd, color=col, alpha=0.15)
ax.set_xlabel('Hz'); ax.set_ylabel('log10 relative power (channel mean)')
ax.set_title('Class spectra S_0(f), S_1(f) (mean +/- 1 sd across recordings)')
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'spectra.png')); plt.close(fig)

# --------------------------------------------------------------- 6. epoch count: i.i.d. theory vs reality
from features import STD
ep_feats, ep_subj = [], []
for p in files:
    z = np.load(p)
    if str(z['name']) not in key:
        continue
    g = ~z['bad']
    P = z['psd'][g].astype(np.float64).mean(1)  # channel-mean PSD per epoch
    f = z['freqs']
    bp = lambda lo, hi: P[:, (f >= lo) & (f < hi)].sum(1)
    tot = bp(1, 40)
    E = np.c_[np.log(bp(4, 8) / tot), np.log(bp(4, 8) / bp(8, 13)), np.log(tot),
              np.log(z['kurt'][g].mean(1) + 3), np.log1p(z['spk'][g][..., 1].sum(1)),
              z['sync'][g][:, 2]]
    ep_feats.append(E); ep_subj.append(key[str(z['name'])])
order = np.argsort(ep_subj)
ep_feats = [ep_feats[i] for i in order]
rng = np.random.default_rng(1)
Ns = [1, 2, 5, 10, 20, 50, 100, 200]
emp = {N: [] for N in Ns}
llr_ep = [None] * n
for i in range(n):
    tr = np.arange(n) != i
    pool = lambda c: np.vstack([ep_feats[j][rng.choice(len(ep_feats[j]), 60)] for j in np.flatnonzero(tr & (y == c))])
    g0, g1 = D.Gauss(pool(0), load=0.05), D.Gauss(pool(1), load=0.05)
    llr_ep[i] = g1.logpdf(ep_feats[i]) - g0.logpdf(ep_feats[i])
for N in Ns:
    a = []
    for r in range(20):
        s = np.array([np.sum(rng.choice(l, min(N, len(l)), replace=False)) for l in llr_ep])
        a.append(D.auc(s, y))
    emp[N] = (np.mean(a), np.std(a))
allv = [np.concatenate([llr_ep[i] for i in range(n) if y[i] == c]) for c in (0, 1)]
m0, m1, v0, v1 = allv[0].mean(), allv[1].mean(), allv[0].var(), allv[1].var()
smean = np.array([l.mean() for l in llr_ep])
wvar = np.array([l.var() for l in llr_ep])
b0, b1 = smean[y == 0].var(), smean[y == 1].var()
w0, w1 = wvar[y == 0].mean(), wvar[y == 1].mean()
NN = np.logspace(0, np.log10(300), 60)
th_iid = norm.cdf(np.sqrt(NN) * (m1 - m0) / np.sqrt(v0 + v1))
th_re = norm.cdf((m1 - m0) / np.sqrt(b0 + w0 / NN + b1 + w1 / NN))
M['epoch_study'] = dict(per_epoch_llr_mean=[round(m0, 3), round(m1, 3)], per_epoch_llr_var=[round(v0, 3), round(v1, 3)],
                        between_subject_var=[round(b0, 3), round(b1, 3)], within_subject_var=[round(w0, 3), round(w1, 3)],
                        icc=[round(b0 / (b0 + w0), 3), round(b1 / (b1 + w1), 3)],
                        auc_empirical={str(N): round(emp[N][0], 3) for N in Ns},
                        auc_iid_theory_at_300=round(float(norm.cdf(np.sqrt(300) * (m1 - m0) / np.sqrt(v0 + v1))), 4),
                        auc_random_effects_limit=round(float(norm.cdf((m1 - m0) / np.sqrt(b0 + b1))), 3))
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.semilogx(NN, th_iid, '--', color='#718096', label='i.i.d. theory  Phi(sqrt(N) d)  (DC-level-in-WGN analogue)')
ax.semilogx(NN, th_re, '-', color='#dd6b20', label='random-effects theory (between-subject variance)')
ax.errorbar(Ns, [emp[N][0] for N in Ns], [emp[N][1] for N in Ns], fmt='o', color='k', ms=4,
            label='empirical LOSO, sum of N epoch LLRs')
ax.set_xlabel('N = number of 4-s epochs combined'); ax.set_ylabel('AUC')
ax.set_ylim(0.5, 1.01); ax.legend(frameon=False, fontsize=7)
ax.set_title('Why more data stops helping: epochs are not i.i.d. given the class')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'epoch_count.png')); plt.close(fig)

with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
    json.dump(M, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
np.savez(os.path.join(OUT, 'scores.npz'), y=y, subj=subj, fused=fused, cal=cal, sys125=sys125,
         **{f'fam_{k}': v for k, v in fam_scores.items()}, whittle=wh)
print(json.dumps({k: M[k] for k in ('detectors', 'decision_rules', 'within_125Hz_only', 'whittle_lrt_auc',
                                    'epoch_study', 'fused_score_system_auc_within_epileptic',
                                    'fused_score_system_auc_within_healthy', 'calibrated_fused_auc',
                                    'oracle_best_threshold_acc (optimistic, not a valid estimate)')},
                 indent=1, default=str))
