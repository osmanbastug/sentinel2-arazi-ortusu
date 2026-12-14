"""11 - 2026 serisini gözle kontrol: 6 dönem kompoziti + WorldCover sınıflarının yıllık NDVI eğrileri.

Eğriler, WorldCover 2021'in her sınıfından rastgele 3000 pikselin medyanı ve %25–75 aralığı.
(2021 etiketi 2026'da bazı yerlerde değişmiş olabilir; burada amaç sınıfların tipik takvimini görmek.)
Değer kontrolü: su NIR'de koyu, tarım yazın yeşil olmalı.
"""
from pathlib import Path
import json
from datetime import date

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
BG, FG = "#1e1f24", "#e8e8e8"
SINIF = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
WC_KOD = [10, 20, 30, 40, 50, 60, 80, 90]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]

komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
donem = json.loads((HZ / "donemler.json").read_text(encoding="utf-8"))
ndvi = np.load(HZ / "ndvi_seri.npy", mmap_mode="r")
tarih = [date.fromisoformat(t) for t in json.loads((HZ / "seri_tarihler.json").read_text())]
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    wc = s.read(1)

print("Medyan yansıma D4 (Haz–Tem): B04 / B08 / B11")
for k, ad in zip(WC_KOD, SINIF):
    m = wc == k
    if m.sum() > 1000:
        print(f"  {ad:12s} {np.median(komp[3, 2][m]):.3f} {np.median(komp[3, 6][m]):.3f} {np.median(komp[3, 8][m]):.3f}")

fig = plt.figure(figsize=(20, 15), facecolor=BG)
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.25], hspace=0.25, wspace=0.05)
lo_hi = [np.percentile(np.asarray(komp[3, b, ::4, ::4]), [2, 98]) for b in (2, 1, 0)]
for di, (kod, ad) in enumerate(donem):
    rgb = np.dstack([np.clip((np.asarray(komp[di, b]) - lo) / (hi - lo), 0, 1) for b, (lo, hi) in zip((2, 1, 0), lo_hi)])
    ax = fig.add_subplot(gs[0, di]); ax.imshow(rgb[::2, ::2]); ax.set_title(f"{ad} · gerçek renk", color=FG, fontsize=13)
    ax.axis("off")
    yr = np.dstack([np.clip(np.asarray(komp[di, b]) / v, 0, 1) for b, v in ((6, 0.45), (2, 0.2), (1, 0.2))])
    ax = fig.add_subplot(gs[1, di]); ax.imshow(yr[::2, ::2]); ax.set_title(f"{ad} · yanlış renk", color=FG, fontsize=13)
    ax.axis("off")

rng = np.random.default_rng(0)
for parca, siniflar in enumerate([[3, 2, 0, 1], [4, 5, 6, 7]]):
    ax = fig.add_subplot(gs[2, parca * 3:(parca + 1) * 3], facecolor="#24262c")
    for s in siniflar:
        idx = np.flatnonzero(wc.ravel() == WC_KOD[s])
        if len(idx) < 300:
            continue
        sec = rng.choice(idx, min(3000, len(idx)), replace=False)
        seri = np.asarray(ndvi.reshape(len(tarih), -1)[:, np.sort(sec)], np.float32)
        with np.errstate(all="ignore"):
            q1, md, q3 = np.nanpercentile(seri, [25, 50, 75], axis=1)
        ax.fill_between(tarih, q1, q3, color=RENK[s], alpha=0.18, lw=0)
        ax.plot(tarih, md, color=RENK[s], lw=2.6, label=SINIF[s], marker="o", ms=3)
    ax.set_ylim(-0.3, 0.95)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(colors="#bbb", labelsize=11)
    for sp in ax.spines.values():
        sp.set_color("#555")
    ax.grid(color="#3a3a3a", lw=0.6)
    ax.set_ylabel("NDVI (yeşillik)", color="#bbb", fontsize=12)
    ax.legend(fontsize=12, loc="upper right", framealpha=0.85)
    ax.set_title("Sınıfların yıllık yeşillik takvimi (WorldCover 2021 sınıflarına göre, medyan ve %25–75)",
                 color=FG, fontsize=13)
fig.suptitle("Seyrek çevresi · Sentinel-2, Aralık 2025 – Kasım 2026 (60 gün)", color=FG, fontsize=20, y=0.985)
fig.text(0.5, 0.01, "Contains modified Copernicus Sentinel data 2025–2026 · © ESA WorldCover project 2021 (CC BY 4.0)",
         color="#9a9a9a", ha="center", fontsize=11)
fig.savefig(KOK / "gorseller" / "03_seri_2026_onizleme.png", dpi=95, facecolor=BG, bbox_inches="tight")
print("Kaydedildi.")
