# EEG epilepsy detection with classical detection theory

Healthy vs epileptic classification of clinical EEG (.edf) using only likelihood-ratio
tests on estimated class-conditional densities (no learning algorithms).
Report (LaTeX, IEEE single column): `latex/report.tex`, compiled to `latex/report.pdf`.

Dataset: `~/Downloads/iitmandieegs_max/{healthy,epileptic}/*.edf` (100 + 100 files;
one 2-second healthy file is excluded automatically). `manifest.csv` in the dataset
contains patient names: do not share it.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Header inventory, confound check | `eeg/inventory.py` | `results/inventory.csv` |
| Preprocess + per-epoch statistics | `eeg/features.py` | `results/feat/*.npz` |
| One observation vector per recording | `eeg/subject_table.py` | `results/subjects.npz` |
| All detectors, decision rules, figures (LOSO) | `eeg/analysis.py` | `results/metrics.json`, `results/univariate.csv`, `results/figs/` |
| Matched-filter Gaussian vs empirical false alarms | `eeg/mf_tail.py` | `results/mf_tail.json`, `figs/mf_tail.png` |
| Estimation theory: median vs mean, Example-1 shrinkage + hierarchical LRT, Poisson MLE/CRLB, efficiency (needs `AGG=mean python3 eeg/subject_table.py results/feat results/subjects_mean.npz` first) | `eeg/estimation.py` | `results/estimation.json`, `figs/estimation.png` |
| Final classifier: fit densities / classify a new EDF | `eeg/classify.py` | `results/model.json` |
| Visual check of detected spikes | `eeg/plot_events.py` | PNG |

Library code: `eeg/edf.py` (EDF/EDF+ reader), `eeg/detect.py` (densities, LRTs, ROC,
Bayes / NP / minimax / MAP-with-reject), `eeg/families.py` (statistic groups).

```bash
python3 eeg/features.py ~/Downloads/iitmandieegs_max results/feat
python3 eeg/subject_table.py results/feat results/subjects.npz
python3 eeg/analysis.py results
python3 eeg/mf_tail.py ~/Downloads/iitmandieegs_max results
python3 eeg/classify.py fit results/subjects.npz results/model.json
python3 eeg/classify.py run results/model.json some_recording.edf --rule minimax
```

Requires Python 3 with numpy, scipy, matplotlib.

## Headline results (leave-one-recording-out)

- Fused Gaussian LRT (background + transient + network families): AUC 0.784 (95% CI 0.72-0.85)
- Minimax rule: accuracy 72.4%, sensitivity 0.72, specificity 0.73
- Neyman-Pearson alpha = 0.10: P_FA 0.10, P_D 0.44
- Same acquisition system only (86 H vs 58 E): AUC 0.777
- MAP with reject: 91% accuracy on the 18% most confident recordings
