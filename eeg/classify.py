"""Final classification system.

  python3 eeg/classify.py fit results/subjects.npz results/model.json
      -> estimates the class-conditional Gaussian densities of each detector family
         from all labelled recordings and stores them (means, covariances, thresholds).

  python3 eeg/classify.py run results/model.json recording.edf [--rule ml|bayes5|np10|minimax]
      -> preprocesses one EDF, computes the family log-likelihood ratios, sums them, and
         applies the chosen decision rule.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import detect as D
import families as Fm

CFG = {'background': 8, 'transient': 3, 'network': 8}


def transform_params(d):
    """Reproduce the label-free marginal transform of families.load for a new recording."""
    from scipy import stats
    X, names = d['X'], list(d['names'])
    tp = {}
    for j, nm in enumerate(names):
        x = X[:, j]
        if x.min() > 0 and stats.skew(x) > 1:
            tp[nm] = ('log', 0.0)
        elif stats.skew(x) > 1.5:
            tp[nm] = ('logshift', float(-x.min() + np.std(x) * 0.1))
    return tp


def apply_tp(v, nm, tp):
    if nm not in tp:
        return v
    kind, c = tp[nm]
    return np.log(max(v, 1e-12)) if kind == 'log' else np.log(max(v + c, 1e-12))


def fit(sub_path, out):
    d, X, y, names = Fm.load(sub_path)
    model = {'families': {}, 'transform': transform_params(np.load(sub_path))}
    fused = np.zeros(len(y))
    for fam, k in CFG.items():
        idx = [names.index(f) for f in Fm.FAMILIES[fam]]
        sel, J = D.select_features(X[:, idx], y, k)
        feats = [Fm.FAMILIES[fam][s] for s in sel]
        Xs = X[:, [names.index(f) for f in feats]]
        mu, sd = Xs.mean(0), Xs.std(0)
        Z = (Xs - mu) / sd
        g = [D.Gauss(Z[y == c], load=0.1) for c in (0, 1)]
        model['families'][fam] = dict(features=feats, center=mu.tolist(), scale=sd.tolist(),
                                      mu0=g[0].mu.tolist(), L0=g[0].L.tolist(),
                                      mu1=g[1].mu.tolist(), L1=g[1].L.tolist())
        fused += g[1].logpdf(Z) - g[0].logpdf(Z)
    # thresholds for each decision rule, taken from the leave-one-out scores (not in-sample)
    sc = np.load(os.path.join(os.path.dirname(sub_path), 'scores.npz'))
    f_loso, yy = sc['fused'], sc['y']
    model['thresholds'] = {
        'ml': 0.0,
        'bayes5': float(D.bayes_threshold(0.5, c10=1, c01=5)),
        'np10': float(D.np_threshold(f_loso[yy == 0], 0.10)),
        'minimax': float(D.minimax_threshold(f_loso, yy)),
    }
    json.dump(model, open(out, 'w'), indent=1)
    print('saved', out, {f: m['features'] for f, m in model['families'].items()})


def gauss_logpdf(z, mu, L):
    L = np.array(L); r = np.linalg.solve(L, z - np.array(mu))
    return -0.5 * r @ r - np.log(np.diag(L)).sum()


def run(model_path, edf, rule='minimax'):
    import features as F
    import subject_table as S
    model = json.load(open(model_path))
    with tempfile.TemporaryDirectory() as tmp:
        out, msg = F.process(('unknown', edf, tmp))
        if not os.path.exists(out):
            raise SystemExit(f'cannot analyse: {msg}')
        feat = S.subject_features(np.load(out))
    total, parts = 0.0, {}
    for fam, m in model['families'].items():
        v = np.array([apply_tp(feat[f], f, model['transform']) for f in m['features']])
        z = (v - np.array(m['center'])) / np.array(m['scale'])
        llr = gauss_logpdf(z, m['mu1'], m['L1']) - gauss_logpdf(z, m['mu0'], m['L0'])
        parts[fam] = round(float(llr), 3)
        total += llr
    thr = model['thresholds'][rule]
    return dict(file=os.path.basename(edf), family_llr=parts, fused_llr=round(float(total), 3),
                rule=rule, threshold=round(thr, 3), decision='EPILEPTIC' if total > thr else 'HEALTHY')


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit(sys.argv[2], sys.argv[3])
    else:
        rule = sys.argv[sys.argv.index('--rule') + 1] if '--rule' in sys.argv else 'minimax'
        for p in sys.argv[3:]:
            if p.startswith('--') or p in ('ml', 'bayes5', 'np10', 'minimax'):
                continue
            print(json.dumps(run(sys.argv[2], p, rule)))
