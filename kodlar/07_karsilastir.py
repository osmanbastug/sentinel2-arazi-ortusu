"""07 - Model (tur0) ile WorldCover'ı karşılaştır; insana gidecek işin büyüklüğünü ölç.

- Ayrışma: modelin sınıfı != WorldCover sınıfı.
- Belirsizlik: modelin en yüksek olasılığı < 0,6.
- İnceleme birimi: ayrışan/belirsiz piksellerin bitişik lekeleri (en az 10 piksel = 0,1 ha).
  İnsan pikselle değil lekeyle uğraşır; leke sayısı = olası iş yükü.

Çıktılar: veri/hazir/tur0_ayrisma_ozet.json, gorseller/02_tur0_karsilastirma.png, veri/cikti/tur0_tahmin.tif
"""
from pathlib import Path
import json

import numpy as np
import rasterio
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

KOK = Path(__file__).resolve().parents[1]
HAZIR = KOK / "veri" / "hazir"
CIKTI = KOK / "veri" / "cikti"; CIKTI.mkdir(exist_ok=True)
AD = "tur0"

ist = json.loads((HAZIR / "istatistik.json").read_text(encoding="utf-8"))
SINIF = ist["sinif_ad"]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]

y = np.load(HAZIR / "etiket.npy")
olas = np.load(HAZIR / f"{AD}_olasilik.npy").astype(np.float32)
tahmin = olas.argmax(0).astype(np.uint8)
guven = olas.max(0)

# GeoTIFF olarak kaydet (ArcGIS'te açılabilsin)
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    prof = s.profile
with rasterio.open(CIKTI / f"{AD}_tahmin.tif", "w", **{**prof, "nodata": 255}) as d:
    d.write(tahmin, 1)
    d.write_colormap(1, {i: tuple(int(RENK[i][j:j + 2], 16) for j in (1, 3, 5)) for i in range(len(SINIF))})

gecerli = y < 255
ayrisma = gecerli & (tahmin != y)
belirsiz = gecerli & (guven < 0.6)
aday = ayrisma | belirsiz
etiket, n = ndimage.label(aday, structure=np.ones((3, 3)))
boy = np.bincount(etiket.ravel())[1:]
buyuk = boy >= 10

# hangi sınıf çiftleri en çok ayrışıyor
cift = {}
for a in range(len(SINIF)):
    for b in range(len(SINIF)):
        if a != b:
            k = int(((y == a) & (tahmin == b)).sum())
            if k:
                cift[f"WC {SINIF[a]} -> model {SINIF[b]}"] = round(100 * k / gecerli.sum(), 2)
cift = dict(sorted(cift.items(), key=lambda kv: -kv[1])[:10])

ozet = {
    "ayrisma_piksel_%": round(100 * ayrisma.sum() / gecerli.sum(), 2),
    "belirsiz_piksel_%": round(100 * belirsiz.sum() / gecerli.sum(), 2),
    "aday_piksel_%": round(100 * aday.sum() / gecerli.sum(), 2),
    "aday_leke_sayisi_hepsi": int(n),
    "aday_leke_sayisi_en_az_10px": int(buyuk.sum()),
    "buyuk_lekelerin_kapsadigi_aday_piksel_%": round(100 * boy[buyuk].sum() / boy.sum(), 1),
    "en_cok_ayrisan_ciftler_(alan_%)": cift,
    "model_sinif_dagilimi_%": {SINIF[i]: round(100 * ((tahmin == i) & gecerli).sum() / gecerli.sum(), 2) for i in range(len(SINIF))},
}
(HAZIR / f"{AD}_ayrisma_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))

# --- görsel ---
BG, FG = "#1e1f24", "#e8e8e8"
with rasterio.open(KOK / "veri" / "s2" / "2021-07-16.tif") as s:
    r = s.read([3, 2, 1]).astype(np.float32)
lo, hi = np.percentile(r[r > 0], [2, 98])
rgb = np.clip((r - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)
cm = ListedColormap(RENK)
yg = np.where(gecerli, y, np.nan)
tg = np.where(gecerli, tahmin, np.nan)

fig, eks = plt.subplots(2, 2, figsize=(16, 17), facecolor=BG)
eks[0, 0].imshow(rgb); eks[0, 0].set_title("Sentinel-2 · 16 Temmuz 2021", color=FG, fontsize=16)
eks[0, 1].imshow(yg, cmap=cm, vmin=-0.5, vmax=7.5, interpolation="nearest"); eks[0, 1].set_title("ESA WorldCover 2021 (hazır etiket)", color=FG, fontsize=16)
eks[1, 0].imshow(tg, cmap=cm, vmin=-0.5, vmax=7.5, interpolation="nearest"); eks[1, 0].set_title("Kendi modelimiz (U-Net, tur 0)", color=FG, fontsize=16)
gri = rgb.mean(2)
eks[1, 1].imshow(gri, cmap="gray", alpha=1)
ov = np.zeros((*aday.shape, 4)); ov[ayrisma] = (1, 0.25, 0.2, 0.85); ov[belirsiz & ~ayrisma] = (1, 0.85, 0.1, 0.85)
eks[1, 1].imshow(ov)
eks[1, 1].set_title("İnsana gidecek adaylar", color=FG, fontsize=16)
eks[1, 1].legend(handles=[Patch(color=(1, 0.25, 0.2), label="Model ≠ WorldCover"),
                          Patch(color=(1, 0.85, 0.1), label="Model emin değil (< %60)")],
                 loc="lower left", fontsize=12, framealpha=0.85)
eks[0, 1].legend(handles=[Patch(color=RENK[i], label=SINIF[i]) for i in range(len(SINIF))],
                 loc="lower left", fontsize=11, ncol=2, framealpha=0.85)
for ax in eks.flat:
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Seyrek çevresi 20 × 20 km · Model ile hazır etiketin karşılaştırması", color=FG, fontsize=20, y=0.99)
fig.text(0.5, 0.008, "Contains modified Copernicus Sentinel data 2021 · © ESA WorldCover project 2021 (CC BY 4.0)",
         color="#9a9a9a", ha="center", fontsize=11)
fig.tight_layout(rect=(0, 0.015, 1, 0.97), h_pad=2.5)
fig.savefig(KOK / "gorseller" / "02_tur0_karsilastirma.png", dpi=100, facecolor=BG)
print("Kaydedildi.")
