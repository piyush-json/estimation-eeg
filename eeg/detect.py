"""Detection-theory toolkit: Gaussian / KDE class-conditional densities, LRTs,
ROC analysis, and the Bayes / Neyman-Pearson / minimax / MAP-with-reject decision rules.

Nothing here is a learning algorithm: the only thing estimated from data is the
probability density of an observation under each hypothesis (MLE of mean / covariance,
or a kernel density estimate), exactly as in a plug-in likelihood-ratio test.
"""
import numpy as np
from scipy import stats
from scipy.stats import norm

# ---------------------------------------------------------------- ROC utilities

def roc(score, y):
    """Empirical ROC of the test 'decide H1 if score > gamma' over all gamma."""
    o = np.argsort(-score, kind='mergesort')
    s, yy = score[o], y[o]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    keep = np.r_[np.diff(s) != 0, True]
    pd = np.r_[0, tp[keep] / yy.sum()]
    pf = np.r_[0, fp[keep] / (1 - yy).sum()]
    thr = np.r_[np.inf, s[keep]]
    return pf, pd, thr


def auc(score, y):
    r = stats.rankdata(score)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def auc_ci(score, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    a = []
    for _ in range(B):
        b = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        a.append(auc(score[b], y[b]))
    return np.percentile(a, [2.5, 97.5])


def pd_at_pfa(score, y, alpha):
    pf, pd, _ = roc(score, y)
    return np.interp(alpha, pf, pd)


# ---------------------------------------------------------------- densities

class Gauss:
    """Multivariate Gaussian, MLE mean & covariance, optional diagonal loading."""

    def __init__(self, X, load=0.0, diag=False):
        X = np.atleast_2d(X.T).T
        self.mu = X.mean(0)
        C = np.atleast_2d(np.cov(X.T, bias=True))
        if diag:
            C = np.diag(np.diag(C))
        k = C.shape[0]
        C = (1 - load) * C + load * np.trace(C) / k * np.eye(k)
        self.L = np.linalg.cholesky(C)
        self.logdet = 2 * np.log(np.diag(self.L)).sum()
        self.k = k

    def logpdf(self, X):
        X = np.atleast_2d(X.T).T
        z = np.linalg.solve(self.L, (X - self.mu).T)
        return -0.5 * (z ** 2).sum(0) - 0.5 * self.logdet - 0.5 * self.k * np.log(2 * np.pi)


class KDE1:
    """1-D Gaussian kernel density estimate (Silverman bandwidth)."""

    def __init__(self, x):
        self.x = np.asarray(x, float)
        s = min(self.x.std(), stats.iqr(self.x) / 1.349) or self.x.std() or 1.0
        self.h = 0.9 * s * len(self.x) ** (-0.2)

    def logpdf(self, t):
        t = np.atleast_1d(t)[:, None]
        z = (t - self.x[None]) / self.h
        return np.log(np.exp(-0.5 * z ** 2).mean(1) / (self.h * np.sqrt(2 * np.pi)) + 1e-300)


def j_divergence(x0, x1):
    """Symmetric KL (J) divergence between 1-D Gaussian fits; reduces to the deflection
    coefficient d^2 = (mu1-mu0)^2 / sigma^2 when the variances are equal."""
    m0, m1, v0, v1 = x0.mean(), x1.mean(), x0.var() + 1e-12, x1.var() + 1e-12
    return 0.5 * ((v0 / v1 + v1 / v0 - 2) + (m1 - m0) ** 2 * (1 / v0 + 1 / v1))


# ---------------------------------------------------------------- LRT detectors (LOSO)

def select_features(X, y, k, max_corr=0.85):
    """Rank by J-divergence, greedily skip near-duplicates (|r| > max_corr)."""
    J = np.array([j_divergence(X[y == 0, j], X[y == 1, j]) for j in range(X.shape[1])])
    order = np.argsort(-J)
    sel = []
    R = np.corrcoef(X.T)
    for j in order:
        if all(abs(R[j, s]) < max_corr for s in sel):
            sel.append(j)
        if len(sel) == k:
            break
    return np.array(sel), J


def gauss_llr(Xtr, ytr, Xte, load=0.1, diag=False, shared=False):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Z, Zt = (Xtr - mu) / sd, (Xte - mu) / sd
    if shared:
        R = np.vstack([Z[ytr == c] - Z[ytr == c].mean(0) for c in (0, 1)])
        g0 = Gauss(R, load, diag); g1 = Gauss(R, load, diag)
        g0.mu, g1.mu = Z[ytr == 0].mean(0), Z[ytr == 1].mean(0)
    else:
        g0, g1 = Gauss(Z[ytr == 0], load, diag), Gauss(Z[ytr == 1], load, diag)
    return g1.logpdf(Zt) - g0.logpdf(Zt)


def kde_nb_llr(Xtr, ytr, Xte):
    out = np.zeros(len(Xte))
    for j in range(Xtr.shape[1]):
        out += KDE1(Xtr[ytr == 1, j]).logpdf(Xte[:, j]) - KDE1(Xtr[ytr == 0, j]).logpdf(Xte[:, j])
    return out


def loso(X, y, k=None, method='gauss', load=0.1, diag=False, shared=False, groups=None):
    """Leave-one-recording-out plug-in LRT. Feature selection (if k) is redone inside
    every fold using the training recordings only."""
    n = len(y)
    s = np.zeros(n)
    chosen = []
    for i in range(n):
        tr = np.arange(n) != i
        Xtr, ytr = X[tr], y[tr]
        if k is not None:
            sel, _ = select_features(Xtr, ytr, k)
        else:
            sel = np.arange(X.shape[1])
        chosen.append(sel)
        if method == 'gauss':
            s[i] = gauss_llr(Xtr[:, sel], ytr, X[i:i + 1, sel], load, diag, shared)[0]
        else:
            s[i] = kde_nb_llr(Xtr[:, sel], ytr, X[i:i + 1, sel])[0]
    return s, chosen


# ---------------------------------------------------------------- decision rules

def evaluate_rule(score, y, thr):
    d = score > thr
    tp = np.sum(d & (y == 1)); tn = np.sum(~d & (y == 0))
    return dict(threshold=float(thr), acc=float((tp + tn) / len(y)),
                sens=float(tp / y.sum()), spec=float(tn / (len(y) - y.sum())),
                pfa=float(1 - tn / (len(y) - y.sum())), pd=float(tp / y.sum()))


def np_threshold(h0_scores, alpha):
    """Neyman-Pearson: smallest gamma with empirical P(score > gamma | H0) <= alpha."""
    return np.quantile(h0_scores, 1 - alpha, method='higher')


def bayes_threshold(p1, c10=1.0, c01=1.0, c00=0.0, c11=0.0):
    """ln(eta) for an LLR test; eta = p0 (C10 - C00) / (p1 (C01 - C11))."""
    return np.log((1 - p1) * (c10 - c00) / (p1 * (c01 - c11)))


def minimax_threshold(score, y, cf=1.0, cm=1.0):
    """Threshold where the ROC meets the line C_M * P_M = C_F * P_F (equalizer rule)."""
    pf, pd, thr = roc(score, y)
    g = cm * (1 - pd) - cf * pf
    i = np.argmin(np.abs(g))
    return thr[i] if np.isfinite(thr[i]) else thr[1]


def score_llr_calibrate(train_scores, train_y, test_scores):
    """Second-stage plug-in LRT on the scalar detector output: Gaussian fits of the score
    under each hypothesis -> a properly scaled log-likelihood ratio."""
    g0 = norm(train_scores[train_y == 0].mean(), train_scores[train_y == 0].std())
    g1 = norm(train_scores[train_y == 1].mean(), train_scores[train_y == 1].std())
    return g1.logpdf(test_scores) - g0.logpdf(test_scores)


def calibrated_loso(score, y):
    out = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        out[i] = score_llr_calibrate(score[tr], y[tr], score[i:i + 1])[0]
    return out


def map_with_reject(llr, y, p1, alpha):
    """MAP with erasure: decide Hk only if P(Hk|R) > 1 - alpha."""
    post1 = 1 / (1 + np.exp(-(llr + np.log(p1 / (1 - p1)))))
    conf = np.maximum(post1, 1 - post1)
    keep = conf > 1 - alpha
    dec = post1 > 0.5
    acc = np.mean(dec[keep] == y[keep]) if keep.any() else np.nan
    return dict(alpha=alpha, coverage=float(keep.mean()), acc_decided=float(acc),
                n_decided=int(keep.sum()))
