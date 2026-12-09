"""Minimal EDF / EDF+ reader (no third-party dependency beyond numpy).

Reads the header, then memory-maps the data records so that only the
requested time ranges of the requested channels are ever loaded.
"""
import os
import numpy as np


class EDF:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            h = f.read(256)
            self.version = h[0:8].decode("ascii", "ignore").strip()
            self.patient = h[8:88].decode("latin-1", "ignore").strip()
            self.recording = h[88:168].decode("latin-1", "ignore").strip()
            self.startdate = h[168:176].decode("ascii", "ignore").strip()
            self.starttime = h[176:184].decode("ascii", "ignore").strip()
            self.header_bytes = int(h[184:192])
            self.reserved = h[192:236].decode("ascii", "ignore").strip()
            self.n_records = int(h[236:244])
            self.record_dur = float(h[244:252])
            self.ns = ns = int(h[252:256])
            hh = f.read(ns * 256)

        def field(off, width):
            out = []
            for i in range(ns):
                s = hh[off + i * width: off + (i + 1) * width]
                out.append(s.decode("latin-1", "ignore").strip())
            return out, off + ns * width

        o = 0
        self.labels, o = field(o, 16)
        self.transducer, o = field(o, 80)
        self.phys_dim, o = field(o, 8)
        pmin, o = field(o, 8)
        pmax, o = field(o, 8)
        dmin, o = field(o, 8)
        dmax, o = field(o, 8)
        self.prefilter, o = field(o, 80)
        nsamp, o = field(o, 8)

        def num(lst):
            out = []
            for s in lst:
                try:
                    out.append(float(s))
                except ValueError:
                    out.append(np.nan)
            return np.array(out)

        self.pmin, self.pmax = num(pmin), num(pmax)
        self.dmin, self.dmax = num(dmin), num(dmax)
        self.nsamp = num(nsamp).astype(int)
        self.fs = self.nsamp / self.record_dur
        with np.errstate(divide="ignore", invalid="ignore"):
            self.gain = (self.pmax - self.pmin) / (self.dmax - self.dmin)
        self.offset = self.pmin - self.gain * self.dmin
        # physical unit scale -> microvolts
        self.to_uv = np.array([{"uv": 1.0, "µv": 1.0, "mv": 1e3, "v": 1e6, "nv": 1e-3}
                               .get(u.lower().replace("\xb5", "µ"), 1.0) for u in self.phys_dim])

        rec_len = int(self.nsamp.sum())
        size = os.path.getsize(path)
        n_rec_file = (size - self.header_bytes) // (2 * rec_len)
        if self.n_records < 0 or self.n_records > n_rec_file:
            self.n_records = int(n_rec_file)  # truncated / unknown-length files
        self._rec_len = rec_len
        self._starts = np.concatenate([[0], np.cumsum(self.nsamp)[:-1]])
        self._mm = None
        self.duration = self.n_records * self.record_dur

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype="<i2", mode="r",
                                 offset=self.header_bytes,
                                 shape=(self.n_records, self._rec_len))
        return self._mm

    def is_annotation(self, i):
        return "annotation" in self.labels[i].lower()

    def read(self, chans, t0, t1):
        """Return array (len(chans), n) in microvolts for [t0, t1) seconds.

        All requested channels must share one sampling rate.
        """
        fs = self.fs[chans[0]]
        r0 = int(np.floor(t0 / self.record_dur))
        r1 = int(np.ceil(t1 / self.record_dur))
        r1 = min(r1, self.n_records)
        block = np.asarray(self.mm[r0:r1])
        out = []
        for c in chans:
            s, n = self._starts[c], self.nsamp[c]
            x = block[:, s:s + n].reshape(-1).astype(np.float64)
            x = (x * self.gain[c] + self.offset[c]) * self.to_uv[c]
            out.append(x)
        x = np.vstack(out)
        a = int(round((t0 - r0 * self.record_dur) * fs))
        b = a + int(round((t1 - t0) * fs))
        return x[:, a:b]
