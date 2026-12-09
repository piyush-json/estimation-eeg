"""Stage 4: the estimation-theory side of the detector.

  A. Epoch aggregation as an estimator choice: median (minimum-absolute-error / ABS)
     versus mean (MMSE / Gaussian MLE) of each recording's statistics.
  B. Linear Gaussian model with Gaussian prior (course Example 1) applied to EEG:
        r_i = a + n_i,   a ~ N(mu_k, B_k) (between recordings),  n_i ~ N(0, W_k) (within)
     -> MMSE / MAP shrinkage estimate of a recording's true value, its posterior variance,
     -> and the hierarchical likelihood-ratio test that follows from the marginal density.
  C. Poisson model of spike counts (course Example 6): MLE of the rate, CRLB, an index-of-
     dispersion test of the Poisson assumption, and Poisson vs Gamma-Poisson LRTs.
  D. CRLB / efficiency check of the sample-mean estimator on real epochs (course Example 5).
  E. Estimation error in the plug-in class densities and the over-confidence it causes.

Run:  python3 eeg/estimation.py results
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import gammaln

sys.path.insert(0, os.path.dirname(__file__))
import detect as D
import families as Fm

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
FIG = os.path.join(OUT, 'figs')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 120})
CH, CE, GR, OR = '#2b6cb0', '#c53030', '#718096', '#dd6b20'
E = {}
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ A. median vs mean
CFG = {'background': 8, 'transient': 3, 'network': 8}
agg = {}
for tag, path in (('median (ABS estimator)', 'subjects.npz'), ('mean (MMSE / Gaussian MLE)', 'subjects_mean.npz')):
    d, X, y, names = Fm.load(os.path.join(OUT, path))
    fam = {}
    for f, k in CFG.items():
        idx = [names.index(v) for v in Fm.FAMILIES[f]]
        fam[f] = D.loso(X[:, idx], y, k=k)[0]
    fused = sum(fam.values())
    agg[tag] = dict(fused_auc=round(D.auc(fused, y), 3), **{f'{f}_auc': round(D.auc(s, y), 3) for f, s in fam.items()})
E['A_aggregation'] = agg

# ------------------------------------------------------------------ epoch-level data
d, X, y, names = Fm.load(os.path.join(OUT, 'subjects.npz'))
subj = [str(s) for s in d['subj']]
key = {s: i for i, s in enumerate(subj)}
n = len(y)
EP = [None] * n
CNT = [None] * n
FEATS = ['log rel. theta', 'log theta/alpha', 'log total power', 'log(kurtosis+3)', 'log(1+spikes)', 'theta synchrony']
for p in sorted(glob.glob(os.path.join(OUT, 'feat', '*.npz'))):
    z = np.load(p)
    nm = str(z['name'])
    if nm not in key:
        continue
    i = key[nm]
    g = ~z['bad']
    P = z['psd'][g].astype(np.float64).mean(1)
    f = z['freqs']
    bp = lambda lo, hi: P[:, (f >= lo) & (f < hi)].sum(1)
    tot = bp(1, 40)
    EP[i] = np.c_[np.log(bp(4, 8) / tot), np.log(bp(4, 8) / bp(8, 13)), np.log(tot),
                  np.log(z['kurt'][g].mean(1) + 3), np.log1p(z['spk'][g][..., 1].sum(1)), z['sync'][g][:, 2]]
    # distinct discharges per epoch ~ the busiest derivation's count in that epoch (score > 5)
    CNT[i] = z['spk'][g][..., 1].max(1).astype(float)
dim = EP[0].shape[1]


def psd_clip(C, floor=1e-6):
    w, V = np.linalg.eigh((C + C.T) / 2)
    return (V * np.maximum(w, floor)) @ V.T


def hier_params(idx):
    """MLE / moment estimates of mu, B (between) and W (within) from a set of recordings."""
    means = np.array([EP[j].mean(0) for j in idx])
    Ns = np.array([len(EP[j]) for j in idx])
    W = sum(np.cov(EP[j].T, bias=True) * len(EP[j]) for j in idx) / Ns.sum()
    mu = means.mean(0)
    B = psd_clip(np.cov(means.T, bias=True) - W * np.mean(1.0 / Ns), 1e-4)
    return mu, B, W


def mvn_logpdf(x, mu, C):
    L = np.linalg.cholesky(C)
    z = np.linalg.solve(L, x - mu)
    return -0.5 * z @ z - np.log(np.diag(L)).sum()


# ------------------------------------------------------------------ B. hierarchical model
Ns_grid = [1, 2, 5, 10, 20, 50, 100, 200]
lr = {m: {N: [] for N in Ns_grid} for m in ('iid', 'hier_mean', 'hier_full')}
full_scores = {m: np.zeros(n) for m in lr}
params_all = {}
for i in range(n):
    tr = np.arange(n) != i
    pk = [hier_params(np.flatnonzero(tr & (y == c))) for c in (0, 1)]
    r = EP[i]
    for N in Ns_grid + [len(r)]:
        sub = r[:min(N, len(r))]
        Nn = len(sub)
        rb = sub.mean(0)
        dev = sub - rb
        S = np.einsum('ti,tj->ij', dev, dev)
        s = {}
        s['iid'] = sum(mvn_logpdf(sub[t], pk[1][0], pk[1][1] + pk[1][2]) - mvn_logpdf(sub[t], pk[0][0], pk[0][1] + pk[0][2]) for t in range(Nn))
        mterm = mvn_logpdf(rb, pk[1][0], pk[1][1] + pk[1][2] / Nn) - mvn_logpdf(rb, pk[0][0], pk[0][1] + pk[0][2] / Nn)
        s['hier_mean'] = mterm
        wterm = 0.0
        if Nn > 1:
            for c, sg in ((1, 1), (0, -1)):
                Wc = pk[c][2]
                wterm += sg * (-(Nn - 1) / 2 * np.linalg.slogdet(Wc)[1] - 0.5 * np.trace(np.linalg.solve(Wc, S)))
        s['hier_full'] = mterm + wterm
        for m in s:
            if N == len(r) and N not in Ns_grid:
                full_scores[m][i] = s[m]
            elif N in Ns_grid:
                lr[m][N].append(s[m])
                if N == 200:
                    full_scores[m][i] = s[m]
auc_vs_N = {m: {str(N): round(D.auc(np.array(v[N]), y), 3) for N in Ns_grid} for m, v in lr.items()}
mu_p, B_p, W_p = hier_params(np.arange(n))
E['B_hierarchical'] = dict(
    model='r_i = a + n_i, a~N(mu_k,B_k), n_i~N(0,W_k), per 4-s epoch, 6 statistics',
    auc_vs_N=auc_vs_N,
    auc_full={m: round(D.auc(s, y), 3) for m, s in full_scores.items()},
    # calibration: does the theoretical ML threshold ln(eta)=0 work, and how big are the LLRs?
    ml_rule_at_full_N={m: {k: round(v, 3) for k, v in D.evaluate_rule(s, y, 0.0).items() if k in ('acc', 'sens', 'spec')}
                       for m, s in full_scores.items()},
    median_abs_llr_full_N={m: round(float(np.median(np.abs(s))), 2) for m, s in full_scores.items()},
    median_abs_llr_N5={m: round(float(np.median(np.abs(lr[m][5]))), 2) for m in lr},
    between_over_within_variance_ratio={FEATS[j]: round(B_p[j, j] / W_p[j, j], 3) for j in range(dim)})

# MMSE (= MAP = ABS: Gaussian posterior) shrinkage estimate of a recording's true theta/alpha
j = 1
mse = {'MLE (sample mean)': [], 'MMSE shrinkage': []}
th_mle, th_mmse = [], []
Nq = [1, 2, 3, 5, 8, 12, 20, 35, 60, 100]
sb2, sw2 = B_p[j, j], W_p[j, j]
for N in Nq:
    e1, e2 = [], []
    for i in range(n):
        r = EP[i][:, j]
        if len(r) < 200:
            continue
        tr = np.arange(n) != i
        mu0, B0, W0 = hier_params(np.flatnonzero(tr))
        m, b, w = mu0[j], B0[j, j], W0[j, j]
        truth = r[150:].mean()          # held-out epochs as the reference value
        rb = r[:N].mean()
        a_mmse = (m / b + N * rb / w) / (1 / b + N / w)   # Example 1 posterior mean
        e1.append((rb - truth) ** 2); e2.append((a_mmse - truth) ** 2)
    mse['MLE (sample mean)'].append(np.mean(e1)); mse['MMSE shrinkage'].append(np.mean(e2))
    th_mle.append(sw2 / N); th_mmse.append(sb2 * sw2 / (sw2 + N * sb2))
E['B_shrinkage'] = dict(statistic=FEATS[j], N=Nq, sigma_between2=round(sb2, 4), sigma_within2=round(sw2, 4),
                        mse={k: [round(v, 4) for v in a] for k, a in mse.items()},
                        theory_crlb_sw2_over_N=[round(v, 4) for v in th_mle],
                        theory_posterior_var=[round(v, 4) for v in th_mmse])

# ------------------------------------------------------------------ C. Poisson spike counts
T = np.array([len(c) * 4 / 60 for c in CNT])       # minutes
K = np.array([c.sum() for c in CNT])
lam = K / T                                         # MLE  (Example 6: lambda_hat = mean count)
crlb_sd = np.sqrt(np.maximum(lam, 1e-9) / T)        # sqrt(lambda / T)
disp = np.array([c.var(ddof=1) / max(c.mean(), 1e-9) for c in CNT])
# index-of-dispersion test: (n-1) * D ~ chi2_{n-1} under Poisson
pval = np.array([stats.chi2.sf((len(c) - 1) * dd, len(c) - 1) if c.sum() > 0 else 1.0 for c, dd in zip(CNT, disp)])
# block-bootstrap SE of lambda_hat (blocks of 15 epochs = 1 min) vs CRLB
bse = []
for c in CNT:
    nb = len(c) // 15
    bl = c[:nb * 15].reshape(nb, 15).sum(1)
    bs = [bl[rng.integers(0, nb, nb)].sum() / (nb * 1.0) for _ in range(300)]
    bse.append(np.std(bs))
bse = np.array(bse)
eff = (crlb_sd[lam > 0] / np.maximum(bse[lam > 0], 1e-9)) ** 2


def nb_params(rates, Ts):
    """Gamma(alpha, beta) prior on the rate by moments, removing Poisson noise E[lam]/T."""
    m = rates.mean()
    v = max(rates.var() - np.mean(m / Ts), 1e-6)
    return m * m / v, m / v                         # shape, rate


def nb_logpmf(k, t, a, b):
    return gammaln(k + a) - gammaln(a) - gammaln(k + 1) + a * np.log(b / (b + t)) + k * np.log(t / (b + t))


pois_llr = np.zeros(n); nb_llr = np.zeros(n)
pois_np_dec = np.zeros(n, bool); nb_np_dec = np.zeros(n, bool)
for i in range(n):
    tr = np.arange(n) != i
    l0 = K[tr & (y == 0)].sum() / T[tr & (y == 0)].sum()
    l1 = K[tr & (y == 1)].sum() / T[tr & (y == 1)].sum()
    pois_llr[i] = K[i] * np.log(l1 / l0) - T[i] * (l1 - l0)
    (a0, b0), (a1, b1) = nb_params(lam[tr & (y == 0)], T[tr & (y == 0)]), nb_params(lam[tr & (y == 1)], T[tr & (y == 1)])
    nb_llr[i] = nb_logpmf(K[i], T[i], a1, b1) - nb_logpmf(K[i], T[i], a0, b0)
    # NP threshold at alpha = 0.1 computed from each H0 *model*
    pois_np_dec[i] = K[i] > stats.poisson.isf(0.1, l0 * T[i])
    p_nb = b0 / (b0 + T[i])
    nb_np_dec[i] = K[i] > stats.nbinom.isf(0.1, a0, p_nb)
E['C_poisson'] = dict(
    count='discharges per 4-s epoch (busiest bipolar derivation, score > 5)',
    rate_per_min_median={'healthy': round(float(np.median(lam[y == 0])), 3), 'epileptic': round(float(np.median(lam[y == 1])), 3)},
    dispersion_index_median={'healthy': round(float(np.median(disp[y == 0])), 2), 'epileptic': round(float(np.median(disp[y == 1])), 2)},
    frac_reject_poisson_p001={'healthy': round(float(np.mean(pval[y == 0] < 0.001)), 2), 'epileptic': round(float(np.mean(pval[y == 1] < 0.001)), 2)},
    crlb_over_bootstrap_variance_median=round(float(np.median(eff)), 3),
    between_recording_cv_of_rate={'healthy': round(float(lam[y == 0].std() / lam[y == 0].mean()), 2),
                                  'epileptic': round(float(lam[y == 1].std() / lam[y == 1].mean()), 2)},
    poisson_lrt_auc=round(D.auc(pois_llr, y), 3), gamma_poisson_lrt_auc=round(D.auc(nb_llr, y), 3),
    np_alpha_0p1_poisson_model={'achieved_pfa': round(float(pois_np_dec[y == 0].mean()), 3), 'pd': round(float(pois_np_dec[y == 1].mean()), 3)},
    np_alpha_0p1_gamma_poisson_model={'achieved_pfa': round(float(nb_np_dec[y == 0].mean()), 3), 'pd': round(float(nb_np_dec[y == 1].mean()), 3)})

# ------------------------------------------------------------------ D. CRLB / efficiency of sample mean
rat_inter, rat_contig, rho1 = [], [], []
for r in EP:
    x = r[:, j]
    N = len(x) - len(x) % 2
    x = x[:N]
    w = x.var()
    crlb_diff = 4 * w / N                            # Var(mean_A - mean_B) if epochs independent
    rat_inter.append((x[0::2].mean() - x[1::2].mean()) ** 2 / crlb_diff)
    rat_contig.append((x[:N // 2].mean() - x[N // 2:].mean()) ** 2 / crlb_diff)
    rho1.append(np.corrcoef(x[:-1], x[1:])[0, 1])
rho = np.median(rho1)
E['D_efficiency'] = dict(statistic=FEATS[j],
                         var_ratio_interleaved_halves=round(float(np.mean(rat_inter)), 2),
                         var_ratio_contiguous_halves=round(float(np.mean(rat_contig)), 2),
                         lag1_autocorr_median=round(float(rho), 3),
                         effective_N_per_300_epochs=round(float(300 * (1 - rho) / (1 + rho)), 0))

# ------------------------------------------------------------------ E. plug-in over-confidence
fam_in, fam_out = 0, 0
for f, k in CFG.items():
    idx = [names.index(v) for v in Fm.FAMILIES[f]]
    sel, _ = D.select_features(X[:, idx], y, k)
    Xs = X[:, idx][:, sel]
    fam_in = fam_in + D.gauss_llr(Xs, y, Xs)
    fam_out = fam_out + D.loso(Xs, y)[0]
E['E_plugin'] = dict(mean_abs_llr_in_sample=round(float(np.abs(fam_in).mean()), 2),
                     mean_abs_llr_loso=round(float(np.abs(fam_out).mean()), 2),
                     auc_in_sample=round(D.auc(fam_in, y), 3), auc_loso=round(D.auc(fam_out, y), 3),
                     crlb_note='Var(mu_hat)=sigma^2/n: with n~100 per class each class mean is uncertain by ~0.1 sigma per dimension')

json.dump(E, open(os.path.join(OUT, 'estimation.json'), 'w'), indent=1)
print(json.dumps(E, indent=1))

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
a = ax[0]
a.loglog(Nq, mse['MLE (sample mean)'], 'o', color=GR, label='MLE: sample mean (empirical)')
a.loglog(Nq, th_mle, '--', color=GR, label='CRLB  sigma_w^2 / N')
a.loglog(Nq, mse['MMSE shrinkage'], 'o', color=OR, label='MMSE / MAP shrinkage (empirical)')
a.loglog(Nq, th_mmse, '-', color=OR, label='posterior var  s_b^2 s_w^2/(s_w^2+N s_b^2)')
a.set_xlabel('N epochs observed'); a.set_ylabel('MSE of log theta/alpha estimate')
a.set_title("Example 1 on EEG: shrinkage beats the MLE for short data"); a.legend(frameon=False, fontsize=7)
a = ax[1]
lab = {'iid': 'i.i.d. LRT (ignores between-recording variance)', 'hier_mean': 'hierarchical LRT, mean term N(r_bar; mu_k, B_k+W_k/N)',
       'hier_full': 'hierarchical LRT + within-scatter term'}
for (m, v), c in zip(auc_vs_N.items(), (GR, OR, '#38a169')):
    a.semilogx(Ns_grid, [v[str(N)] for N in Ns_grid], 'o-', color=c, ms=3, label=lab[m])
a.set_xlabel('N epochs'); a.set_ylabel('LOSO AUC'); a.set_ylim(0.6, 0.85)
a.set_title('Detection with the Example-1 marginal density'); a.legend(frameon=False, fontsize=7)
a = ax[2]
a.scatter(lam[y == 0] + 1e-2, disp[y == 0], s=10, color=CH, label='healthy', alpha=.7)
a.scatter(lam[y == 1] + 1e-2, disp[y == 1], s=10, color=CE, label='epileptic', alpha=.7)
a.axhline(1, color='k', lw=1, ls='--', label='Poisson: variance = mean')
a.set_xscale('log'); a.set_yscale('log')
a.set_xlabel('MLE rate lambda_hat (discharges / min)'); a.set_ylabel('index of dispersion  s^2 / mean')
a.set_title('Example 6 on EEG: spike counts are not Poisson'); a.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'estimation.png')); plt.close(fig)
