"""05 - Model girdisini ve etiketini hazırla, alanı eğitim / doğrulama / test bloklarına ayır.

Girdi: 4 tarih x 10 bant = 40 kanal, 2000 x 2000 piksel. Yansıma / 10000 -> bant bazında standartlaştırma
       (ortalama ve sapma SADECE eğitim bloklarından hesaplanır).
Etiket: WorldCover kodları 0..7 sınıf numarasına çevrilir. 255 = kullanılmaz.

Bölme: Alan 8 x 8 = 64 bloğa (her biri 2,5 x 2,5 km) ayrılır. Komşu pikseller birbirine çok
benzediği için rastgele piksel değil BLOK ayırıyoruz; yoksa model ezber yapıp yüksek puan alır.
44 blok eğitim, 10 doğrulama, 10 test. Sınıf oranları üç bölümde de alanın geneline en yakın
olacak şekilde 5000 rastgele dağılım denenip en iyisi seçilir.

Çıktı: veri/hazir/girdi.npy (float16, 40x2000x2000), etiket.npy (uint8), bolme.npy (0/1/2),
       istatistik.json, gorseller/01_blok_bolme.png
"""
from pathlib import Path
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

KOK = Path(__file__).resolve().parents[1]
HAZIR = KOK / "veri" / "hazir"
HAZIR.mkdir(parents=True, exist_ok=True)

TARIHLER = ["2021-02-26", "2021-04-12", "2021-07-16", "2021-10-29"]
WC_KOD = [10, 20, 30, 40, 50, 60, 80, 90]
SINIF_AD = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
BLOK_N = 8
N_DOG, N_TEST = 10, 10

# --- girdi ---
katman = []
for t in TARIHLER:
    with rasterio.open(KOK / "veri" / "s2" / f"{t}.tif") as s:
        katman.append(s.read().astype(np.float32) / 10000.0)
        prof = s.profile
x = np.concatenate(katman)  # 40 x H x W
C, H, W = x.shape

# --- etiket ---
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    wc = s.read(1)
y = np.full(wc.shape, 255, np.uint8)
for i, k in enumerate(WC_KOD):
    y[wc == k] = i
y[(x == 0).all(0)] = 255

# --- blok bölme ---
bs = H // BLOK_N
blok_sinif = np.zeros((BLOK_N * BLOK_N, len(WC_KOD)))
for b in range(BLOK_N * BLOK_N):
    r, c = divmod(b, BLOK_N)
    yy = y[r * bs:(r + 1) * bs, c * bs:(c + 1) * bs]
    blok_sinif[b] = np.bincount(yy[yy < 255], minlength=len(WC_KOD))
genel = blok_sinif.sum(0) / blok_sinif.sum()

rng = np.random.default_rng(42)
en_iyi, en_iyi_puan = None, np.inf
for _ in range(5000):
    p = rng.permutation(BLOK_N * BLOK_N)
    dog, test = p[:N_DOG], p[N_DOG:N_DOG + N_TEST]
    puan = 0
    for grup in (dog, test):
        d = blok_sinif[grup].sum(0); d = d / d.sum()
        # nadir sınıfların da temsil edilmesi için oransal fark (log ölçeğinde)
        puan += np.abs(np.log((d + 1e-3) / (genel + 1e-3))).sum()
    if puan < en_iyi_puan:
        en_iyi, en_iyi_puan = (dog, test), puan
bolme_blok = np.zeros(BLOK_N * BLOK_N, np.uint8)  # 0 eğitim
bolme_blok[en_iyi[0]] = 1  # doğrulama
bolme_blok[en_iyi[1]] = 2  # test
bolme = np.kron(bolme_blok.reshape(BLOK_N, BLOK_N), np.ones((bs, bs), np.uint8))

# --- standartlaştırma (sadece eğitimden) ---
egt = (bolme == 0) & (y < 255)
ornek = rng.choice(np.flatnonzero(egt), 400_000, replace=False)
xs = x.reshape(C, -1)[:, ornek]
ort, sap = xs.mean(1), xs.std(1) + 1e-6
x = ((x - ort[:, None, None]) / sap[:, None, None]).astype(np.float16)

np.save(HAZIR / "girdi.npy", x)
np.save(HAZIR / "etiket.npy", y)
np.save(HAZIR / "bolme.npy", bolme)

dagilim = {}
for ad, kod in (("egitim", 0), ("dogrulama", 1), ("test", 2)):
    yy = y[(bolme == kod) & (y < 255)]
    c = np.bincount(yy, minlength=len(WC_KOD))
    dagilim[ad] = {SINIF_AD[i]: round(100 * c[i] / c.sum(), 2) for i in range(len(WC_KOD))}
ist = {
    "tarihler": TARIHLER, "bantlar": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    "wc_kod": WC_KOD, "sinif_ad": SINIF_AD, "ortalama": ort.round(5).tolist(), "sapma": sap.round(5).tolist(),
    "blok_boyu_px": bs, "blok_bolme": bolme_blok.tolist(), "sinif_dagilimi_%": dagilim,
    "transform": list(prof["transform"])[:6], "crs": str(prof["crs"]),
}
(HAZIR / "istatistik.json").write_text(json.dumps(ist, ensure_ascii=False, indent=1), encoding="utf-8")
for ad, d in dagilim.items():
    print(ad.ljust(10), "  ".join(f"{k} {v:4.1f}" for k, v in d.items()))

# --- görsel: blok bölme ---
BG, FG = "#1e1f24", "#e8e8e8"
with rasterio.open(KOK / "veri" / "s2" / "2021-07-16.tif") as s:
    r = s.read([3, 2, 1]).astype(np.float32)
lo, hi = np.percentile(r[r > 0], [2, 98])
rgb = np.clip((r - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)
fig, ax = plt.subplots(figsize=(10, 10.6), facecolor=BG)
ax.imshow(rgb)
renk = ListedColormap([(0, 0, 0, 0), (0.2, 0.6, 1, 0.45), (1, 0.5, 0.1, 0.5)])
ax.imshow(bolme, cmap=renk, vmin=-0.5, vmax=2.5, interpolation="nearest")
for i in range(1, BLOK_N):
    ax.axhline(i * bs - 0.5, color="w", lw=0.5, alpha=0.5); ax.axvline(i * bs - 0.5, color="w", lw=0.5, alpha=0.5)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Blok bölme: şeffaf = eğitim (44), mavi = doğrulama (10), turuncu = test (10)\nHer blok 2,5 × 2,5 km",
             color=FG, fontsize=13)
fig.text(0.5, 0.01, "Contains modified Copernicus Sentinel data 2021", color="#9a9a9a", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(KOK / "gorseller" / "01_blok_bolme.png", dpi=110, facecolor=BG)
print("Kaydedildi.")
