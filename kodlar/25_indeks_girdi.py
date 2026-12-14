"""25 - İndeksli girdi: 84 kanala her iki aylık kompozit için NDBI, BSI, MNDWI eklenir (102 kanal).

  NDBI  = (B11 - B08) / (B11 + B08)                         yapılaşma indeksi
  BSI   = ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))   çıplak toprak indeksi
  MNDWI = (B03 - B11) / (B03 + B11)                         su indeksi

Hepsi zaten girdide olan bantlardan hesaplanır (yeni veri yok). Soru: model bu oranları ham bantlardan
kendi öğrenebiliyor mu, yoksa hazır vermek yapılaşmış/çıplak ayrımına yardım ediyor mu?
Standartlaştırma 13_girdi26.py ile aynı yöntem (eğitim bloklarından 400 bin örnek, tohum 0).

Çıktı: veri/hazir26/girdi_indeks.npy (float16, 102 x H x W), istatistik_indeks.json
"""
from pathlib import Path
import json

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
B02, B03, B04, B08, B11 = 0, 1, 2, 6, 8   # kompozit bant sırası: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12

x0 = np.load(HZ / "girdi.npy", mmap_mode="r")
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
y = np.load(HZ / "etiket.npy"); bolme = np.load(HZ / "bolme.npy")
C0, H, W = x0.shape
D = komp.shape[0]
ornek = np.random.default_rng(0).choice(np.flatnonzero((bolme == 0) & (y < 255)), 400_000, replace=False)


def nd(a, b):
    return (a - b) / np.maximum(a + b, 1e-6)


x = np.empty((C0 + 3 * D, H, W), np.float16)
x[:C0] = x0
ist = {"ad": [], "ortalama": [], "sapma": []}
c = C0
for ind in ("NDBI", "BSI", "MNDWI"):
    for d in range(D):
        b = lambda i: np.asarray(komp[d, i], np.float32)
        if ind == "NDBI":
            a = nd(b(B11), b(B08))
        elif ind == "BSI":
            a = nd(b(B11) + b(B04), b(B08) + b(B02))
        else:
            a = nd(b(B03), b(B11))
        a = np.nan_to_num(a)
        v = a.ravel()[ornek]
        m, s = float(v.mean()), float(v.std() + 1e-6)
        x[c] = ((a - m) / s).astype(np.float16)
        ist["ad"].append(f"{ind}_d{d}"); ist["ortalama"].append(round(m, 5)); ist["sapma"].append(round(s, 5))
        c += 1
np.save(HZ / "girdi_indeks.npy", x)
(HZ / "istatistik_indeks.json").write_text(json.dumps(ist, ensure_ascii=False, indent=1), encoding="utf-8")
print("girdi_indeks:", x.shape, "| eklenen:", ", ".join(ist["ad"]))
