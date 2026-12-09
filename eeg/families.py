import numpy as np
from scipy import stats
FAMILIES = {
 'background': ['rel_delta','rel_theta','rel_alpha','rel_beta','rel_gamma','log_power','theta_alpha','slow_fast',
                'peak_alpha_hz','alpha_prominence','spec_entropy','sef90_hz','aperiodic_slope','power_cv','focal_slowing'],
 'transient': ['kurt_med','kurt_p95','kurt_maxch_med','abs_skew','line_length','hjorth_mob','hjorth_comp','ptp_p95',
               'mf_rate_g4','mf_rate_g5','mf_rate_g6','mf_rate_g7','mf_maxch_rate_g5','neo_rate_g10','neo_rate_g20','neo_rate_g40',
               'spk_rate_g4','spk_rate_g5','spk_rate_g6','spk_rate_g8','spk_maxch_g6','spk_maxch_g8','spk_multich_g6','spk_rate_sw5','spk_rate_noFp_g5'],
 'network': ['asym_mean','asym_max','asym_delta_max','asym_theta_max','sync_broad','sync_delta','sync_theta','sync_alpha','sync_beta','sync_delta_p95'],
}
def load(path='results/subjects.npz'):
    d = np.load(path)
    X, names = d['X'].copy(), list(d['names'])
    # label-free marginal Gaussianisation: log of positive, right-skewed statistics
    for j in range(X.shape[1]):
        x = X[:, j]
        if x.min() > 0 and stats.skew(x) > 1:
            X[:, j] = np.log(x)
        elif stats.skew(x) > 1.5:
            X[:, j] = np.log(x - x.min() + np.std(x) * 0.1)
    return d, X, d['y'], names
