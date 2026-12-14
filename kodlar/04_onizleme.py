"""04 - İndirilen veriyi gözle kontrol: 4 mevsim gerçek renk, yaz yanlış renk, WorldCover etiketi.
Ayrıca yansıma değerlerinin makul olup olmadığını yazdırır (su NIR'de düşük, bitki yüksek olmalı).
"""
from pathlib import Path

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

KOK = Path(__file__).resolve().parents[1]
S2 = KOK / "veri" / "s2"
GOR = KOK / "gorseller"
GOR.mkdir(exist_ok=True)

TARIHLER = [("2021-02-26", "Kış · 26 Şubat"), ("2021-04-12", "İlkbahar · 12 Nisan"),
            ("2021-07-16", "Yaz · 16 Temmuz"), ("2021-10-29", "Sonbahar · 29 Ekim")]
# bant sırası: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12


def gergin(a, alt=2, ust=98):
    lo, hi = np.percentile(a[a > 0], [alt, ust])
    return np.clip((a - lo) / (hi - lo), 0, 1)


def rgb(y, idx):
    return np.dstack([gergin(y[i].astype(np.float32)) for i in idx])


with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    wc = s.read(1)

yiginlar = {}
for t, _ in TARIHLER:
    with rasterio.open(S2 / f"{t}.tif") as s:
        yiginlar[t] = s.read()

# --- değer kontrolü ---
print("Medyan yansıma (x10000): su(80) / tarım(40) / yapılaşmış(50)")
for t, y in yiginlar.items():
    satir = []
    for kod in (80, 40, 50):
        m = wc == kod
        satir.append(f"B04 {np.median(y[2][m]):5.0f} B08 {np.median(y[6][m]):5.0f} B11 {np.median(y[8][m]):5.0f}")
    print(t, " | ".join(satir))

# --- görsel ---
BG, FG = "#1e1f24", "#e8e8e8"
renkler = {10: "#1b7f3b", 20: "#8f9b3a", 30: "#c9d66b", 40: "#e8a33c", 50: "#d7263d",
           60: "#a89f91", 80: "#1f6fd1", 90: "#36b3a8"}
adlar = {10: "Ağaç", 20: "Çalılık", 30: "Çayır/otlak", 40: "Tarım", 50: "Yapılaşmış",
         60: "Çıplak", 80: "Su", 90: "Sulak alan"}
kodlar = sorted(renkler)
cmap = ListedColormap([renkler[k] for k in kodlar])
norm = BoundaryNorm([k - 0.5 for k in kodlar] + [kodlar[-1] + 0.5], cmap.N)
# kodlar ardışık değil; her pikseli sıra numarasına çevir
wc_idx = np.full(wc.shape, np.nan)
for i, k in enumerate(kodlar):
    wc_idx[wc == k] = i
cmap_i = ListedColormap([renkler[k] for k in kodlar])

fig, eks = plt.subplots(2, 3, figsize=(18, 12.6), facecolor=BG)
paneller = [(rgb(yiginlar[t], (2, 1, 0)), ad + " (gerçek renk)") for t, ad in TARIHLER]
paneller.append((rgb(yiginlar["2021-07-16"], (6, 2, 1)), "Yaz · yanlış renk (bitki = kırmızı)"))
for ax, (img, baslik) in zip(eks.flat, paneller):
    ax.imshow(img)
    ax.set_title(baslik, color=FG, fontsize=15, pad=8)
ax = eks.flat[5]
ax.imshow(wc_idx, cmap=cmap_i, vmin=-0.5, vmax=len(kodlar) - 0.5, interpolation="nearest")
ax.set_title("ESA WorldCover 2021 (hazır etiket)", color=FG, fontsize=15, pad=8)
ax.legend(handles=[Patch(color=renkler[k], label=adlar[k]) for k in kodlar], loc="lower left",
          fontsize=10, framealpha=0.85, ncol=2)
for ax in eks.flat:
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#444")
fig.suptitle("Seyrek çevresi, 20 × 20 km · Sentinel-2 L2A, 10 m", color=FG, fontsize=20, y=0.985)
fig.text(0.5, 0.01, "Contains modified Copernicus Sentinel data 2021 · © ESA WorldCover project 2021 (CC BY 4.0)",
         color="#9a9a9a", ha="center", fontsize=11)
fig.tight_layout(rect=(0, 0.025, 1, 0.96), h_pad=3.0)
fig.savefig(GOR / "00_veri_onizleme.png", dpi=110, facecolor=BG)
print("Kaydedildi:", GOR / "00_veri_onizleme.png")
