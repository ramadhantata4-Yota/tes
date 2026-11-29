"""stdb.py -- implementasi DBSCAN (spasial) dan ST-DBSCAN (spasio-temporal) + metrik evaluasi."""
from collections import deque
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import davies_bouldin_score, silhouette_score

NOISE = -1
EARTH_R = 6371.0088


def ke_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return EARTH_R * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def busur_ke_tali(d_km):
    return 2 * EARTH_R * np.sin(d_km / (2 * EARTH_R))


def tali_ke_busur(c):
    return 2 * EARTH_R * np.arcsin(np.clip(c / (2 * EARTH_R), 0, 1))


class Tetangga:
    """eps2=None -> DBSCAN (spasial). eps2=hari -> ST-DBSCAN: tetangga = jarak busur <= Eps1 DAN |dt| <= Eps2."""

    def __init__(self, lat, lon, t_hari, eps1, eps2=None):
        self.xyz = ke_xyz(np.asarray(lat, float), np.asarray(lon, float))
        self.t = np.asarray(t_hari, float)
        self.chord, self.eps2 = busur_ke_tali(eps1), eps2
        if eps2 is None:
            self.tree = cKDTree(self.xyz)
        else:
            # sumbu waktu diskalakan agar Eps2 hari = chord km; kubus Chebyshev (p=inf) adalah superset
            # silinder (bola spasial x selang waktu), lalu disaring tepat.
            self.k = self.chord / eps2
            self.tree = cKDTree(np.column_stack([self.xyz, self.t * self.k]))

    def semua(self):
        """Daftar tetangga seluruh titik (termasuk dirinya sendiri)."""
        n = len(self.xyz)
        if self.eps2 is None:
            return self.tree.query_ball_point(self.xyz, self.chord, p=2.0)
        q = np.column_stack([self.xyz, self.t * self.k])
        kand = self.tree.query_ball_point(q, self.chord, p=np.inf)
        out = []
        for i, c in enumerate(kand):
            c = np.asarray(c, dtype=np.int64)
            ok = (np.linalg.norm(self.xyz[c] - self.xyz[i], axis=1) <= self.chord + 1e-9) & \
                 (np.abs(self.t[c] - self.t[i]) <= self.eps2 + 1e-9)
            out.append(c[ok])
        return out


def cluster(lat, lon, t_hari, eps1_km, minpts, eps2_hari=None):
    """DBSCAN bila eps2_hari=None, ST-DBSCAN bila eps2_hari diisi. MinPts menghitung titik itu sendiri."""
    nb = Tetangga(lat, lon, t_hari, eps1_km, eps2_hari).semua()
    n = len(nb)
    jumlah = np.fromiter((len(x) for x in nb), dtype=np.int64, count=n)
    inti = jumlah >= minpts
    label = np.full(n, NOISE, dtype=np.int64)
    cid = 0
    for s in range(n):
        if label[s] != NOISE or not inti[s]:
            continue
        label[s] = cid
        antrean = deque([s])
        while antrean:
            p = antrean.popleft()
            if not inti[p]:
                continue
            for j in nb[p]:
                if label[j] == NOISE:
                    label[j] = cid
                    antrean.append(j)
        cid += 1
    return label, inti, jumlah


def dbscan(lat, lon, eps1_km, minpts):
    return cluster(lat, lon, np.zeros(len(lat)), eps1_km, minpts, None)


def st_dbscan(lat, lon, t_hari, eps1_km, eps2_hari, minpts):
    return cluster(lat, lon, t_hari, eps1_km, minpts, eps2_hari)


# ---------- metrik evaluasi ----------
def proyeksi_km(lat, lon):
    la0, lo0 = np.mean(lat), np.mean(lon)
    x = EARTH_R * np.radians(lon - lo0) * np.cos(np.radians(la0))
    y = EARTH_R * np.radians(lat - la0)
    return np.column_stack([x, y])


def ruang_fitur(xy, t_hari, eps1, eps2, spasio_temporal):
    """Ruang spasial (km) atau spasio-temporal terskala (sumbu waktu x Eps1/Eps2 km/hari)."""
    return np.column_stack([xy, t_hari * (eps1 / eps2)]) if spasio_temporal else xy


def _valid(lab):
    u = np.unique(lab)
    return 2 <= len(u) <= len(lab) - 1


def silhouette_ulang(X, label, mask, seeds, n_sampel=5000):
    """Silhouette pada titik terpilih (mask) -- sampel acak n_sampel, diulang menurut seeds.
    Mengembalikan (rata-rata, simpangan baku, jumlah ulangan valid)."""
    Xm, lm = X[mask], label[mask]
    if not _valid(lm):
        return np.nan, np.nan, 0
    nilai = []
    for sd in seeds:
        idx = np.arange(len(lm))
        if len(idx) > n_sampel:
            idx = np.random.RandomState(sd).choice(idx, n_sampel, replace=False)
        if _valid(lm[idx]):
            nilai.append(silhouette_score(Xm[idx], lm[idx]))
    if not nilai:
        return np.nan, np.nan, 0
    return float(np.mean(nilai)), float(np.std(nilai, ddof=0)), len(nilai)


def dbi(X, label, mask):
    Xm, lm = X[mask], label[mask]
    return float(davies_bouldin_score(Xm, lm)) if _valid(lm) else np.nan
