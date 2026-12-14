"""17 - Tur 0 ile tur 1'i karşılaştır.

1) Asıl ölçü: ayrılan kartlar (masa kararlarının %20'si, tur1o eğitiminde hiç görülmedi).
   Kullanıcının kararıyla piksel ve kart düzeyinde uyum: WorldCover, tur0, tur1o.
   Not: kartlar zaten çelişkili/zor yerlerden seçildi; bu sayı haritanın genel doğruluğu DEĞİLDİR,
   "insan kararı modelin zor yerlerdeki davranışını düzeltiyor mu" sorusunun cevabıdır.
2) WorldCover ile test bloklarında uyum (bilgi amaçlı; WorldCover hakem değil).
3) Harita ne kadar değişti: tur0 -> tur1 değişen piksel, sınıf alanları.

Çıktı: modeller/tur_karsilastirma.json, gorseller/04_tur0_tur1.png, veri/cikti/t26_tur1_tahmin.tif
"""
from pathlib import Path
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MOD = KOK / "modeller"
MASA = KOK / "masa_2026_tur0"  # ilk 2026 masası (205 kart) arşivi
CIKTI = KOK / "veri" / "cikti"; CIKTI.mkdir(exist_ok=True)

kd = json.loads((MASA / "kartlar.json").read_text(encoding="utf-8"))
SINIF, RENK = kd["sinif"], kd["renk"]
kartlar = {k["id"]: k for k in kd["kartlar"]}
karar = json.loads((MASA / "kararlar.json").read_text(encoding="utf-8"))
ayrilan = json.loads((MASA / "ayrilan_kartlar.json").read_text(encoding="utf-8"))
leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
wc = np.load(KOK / "veri" / "hazir" / "etiket.npy")
tah = {ad: np.load(HZ / f"{ad}_tahmin.npy") for ad in ("t26_tur0", "t26_tur1o", "t26_tur1")}
kaynak = {"WorldCover": wc, "tur0": tah["t26_tur0"], "tur1o (ölçüm)": tah["t26_tur1o"]}

# 1) ayrılan kartlar
sonuc = {"ayrilan_kart": len(ayrilan), "kaynaklar": {}}
for ad, harita in kaynak.items():
    px_dogru = px_top = kart_dogru = 0
    sinif_kart = {}
    for kid in ayrilan:
        s = karar[kid]["sinif"]
        v = harita[leke == kartlar[kid]["leke"]]
        px_dogru += int((v == s).sum()); px_top += v.size
        cok = int(np.bincount(v[v < 255], minlength=8).argmax()) if (v < 255).any() else -1
        kart_dogru += cok == s
        d = sinif_kart.setdefault(SINIF[s], [0, 0]); d[0] += cok == s; d[1] += 1
    sonuc["kaynaklar"][ad] = {"piksel_uyum": round(px_dogru / px_top, 3), "kart_uyum": f"{kart_dogru}/{len(ayrilan)}",
                              "kart_uyum_oran": round(kart_dogru / len(ayrilan), 3),
                              "sinifa_gore_kart": {k: f"{a}/{b}" for k, (a, b) in sinif_kart.items()}}

# 2) WorldCover ile test uyumu
sonuc["worldcover_test_uyumu"] = {}
for ad in tah:
    s = json.loads((MOD / f"{ad}_sonuc.json").read_text(encoding="utf-8"))
    sonuc["worldcover_test_uyumu"][ad] = {"genel": s["test"]["genel_dogruluk"], "miou": s["test"]["miou"],
                                          "en_iyi_epoch": s["en_iyi_epoch"]}

# 3) harita değişimi
t0, t1 = tah["t26_tur0"], tah["t26_tur1"]
sonuc["harita_degisimi"] = {
    "degisen_piksel_oran": round(float((t0 != t1).mean()), 4),
    "sinif_alani_ha": {SINIF[i]: {"tur0": int((t0 == i).sum() // 100), "tur1": int((t1 == i).sum() // 100),
                                  "WorldCover": int((wc == i).sum() // 100)} for i in range(8)},
}
(MOD / "tur_karsilastirma.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))

# GeoTIFF
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    prof = s.profile
with rasterio.open(CIKTI / "t26_tur1_tahmin.tif", "w", **{**prof, "nodata": 255}) as d:
    d.write(t1, 1)
    d.write_colormap(1, {i: tuple(int(RENK[i][j:j + 2], 16) for j in (1, 3, 5)) for i in range(8)})

# görsel: WorldCover | tur0 | tur1 | değişen
cmap = ListedColormap(RENK + ["#000000"]); cmap.set_bad("#000000")
fig, ax = plt.subplots(1, 4, figsize=(22, 6.2))
for a, (baslik, h) in zip(ax[:3], (("WorldCover 2021", wc), ("Model tur 0 (2026)", t0), ("Model tur 1 (2026, masa kararlarıyla)", t1))):
    a.imshow(np.ma.masked_equal(h, 255), cmap=cmap, vmin=0, vmax=8, interpolation="nearest"); a.set_title(baslik)
ax[3].imshow(t0 != t1, cmap="gray", interpolation="nearest")
ax[3].set_title(f"Tur 0 → tur 1 değişen (%{100 * sonuc['harita_degisimi']['degisen_piksel_oran']:.1f})")
for a in ax: a.axis("off")
fig.legend(handles=[Patch(color=RENK[i], label=SINIF[i]) for i in range(8)], loc="lower center", ncol=8, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(KOK / "gorseller" / "04_tur0_tur1.png", dpi=110)
print("görsel kaydedildi")
