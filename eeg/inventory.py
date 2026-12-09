"""Scan every .edf under the dataset root, write inventory.csv with header facts."""
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from edf import EDF

root = sys.argv[1]
out = sys.argv[2]
rows = []
labelsets = Counter()
for cls in sorted(os.listdir(root)):
    d = os.path.join(root, cls)
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith(".edf"):
            continue
        p = os.path.join(d, fn)
        try:
            e = EDF(p)
        except Exception as ex:  # noqa
            rows.append(dict(cls=cls, file=fn, error=repr(ex)))
            continue
        eeg = [i for i in range(e.ns) if not e.is_annotation(i)]
        fss = sorted(set(e.fs[eeg].round(3)))
        labelsets.update(e.labels[i] for i in eeg)
        rows.append(dict(cls=cls, file=fn, prefix=''.join(c for c in fn if c.isalpha()).replace('edf', ''),
                         version=e.version, reserved=e.reserved, ns=e.ns, n_eeg=len(eeg),
                         fs=";".join(str(x) for x in fss), dur_min=round(e.duration / 60, 2),
                         start=f"{e.startdate} {e.starttime}", units=";".join(sorted(set(e.phys_dim[i] for i in eeg))),
                         prefilter=e.prefilter[eeg[0]] if eeg else "", labels="|".join(e.labels[i] for i in eeg),
                         size_mb=round(os.path.getsize(p) / 1e6, 1), error=""))
keys = ["cls", "file", "prefix", "version", "reserved", "ns", "n_eeg", "fs", "dur_min", "start", "units",
        "prefilter", "size_mb", "labels", "error"]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})
print(len(rows), "files")
print("label frequency (top 60):")
for k, v in labelsets.most_common(60):
    print(f"  {k!r}: {v}")
