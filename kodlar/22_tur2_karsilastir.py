"""22 - Tur 2 karşılaştırması: yapılaşmış düzeldi mi?

Ölçüm modelleri hiç görmedikleri kartlarda kullanıcı kararıyla karşılaştırılır:
  A) İlk masanın ayrılan 38 kartı (tur1o ve tur2o ikisi de görmedi)
  B) İkinci masanın ayrılan kartları (tur2o görmedi; tur1o da görmedi)
Not: kartlar zor/çelişkili yerlerden seçildi; sayılar haritanın genel doğruluğu değildir.

Çıktı: modeller/tur2_karsilastirma.json, gorseller/05_tur1_tur2.png, veri/cikti/t26_tur2_tahmin.tif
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
CIKTI = KOK / "veri" / "cikti"

wc = np.load(KOK / "veri" / "hazir" / "etiket.npy")
tah = {ad: np.load(HZ / f"{ad}_tahmin.npy") for ad in ("t26_tur0", "t26_tur1o", "t26_tur1", "t26_tur2o", "t26_tur2")}


def olc(masa, kaynaklar):
    kd = json.loads((KOK / masa / "kartlar.json").read_text(encoding="utf-8"))
    SINIF = kd["sinif"]
    kartlar = {k["id"]: k for k in kd["kartlar"]}
    karar = json.loads((KOK / masa / "kararlar.json").read_text(encoding="utf-8"))
    ayrilan = json.loads((KOK / masa / "ayrilan_kartlar.json").read_text(encoding="utf-8"))
    leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
    out = {"kart": len(ayrilan), "kaynaklar": {}}
    for ad, h in kaynaklar.items():
        pd_ = pt = kd_ = 0; sk = {}
        for kid in ayrilan:
            s = karar[kid]["sinif"]; v = h[leke == kartlar[kid]["leke"]]
            pd_ += int((v == s).sum()); pt += v.size
            cok = int(np.bincount(v[v < 255], minlength=8).argmax()) if (v < 255).any() else -1
            kd_ += cok == s
            d = sk.setdefault(SINIF[s], [0, 0]); d[0] += cok == s; d[1] += 1
        out["kaynaklar"][ad] = {"kart": f"{kd_}/{len(ayrilan)}", "piksel": round(pd_ / pt, 3),
                                "sinifa_gore": {k: f"{a}/{b}" for k, (a, b) in sk.items()}}
    return out, SINIF, kd["renk"]


A, SINIF, RENK = olc("masa_2026_tur0", {"WorldCover": wc, "tur0": tah["t26_tur0"], "tur1o": tah["t26_tur1o"], "tur2o": tah["t26_tur2o"]})
B, _, _ = olc("masa_2026_tur1", {"WorldCover": wc, "tur1o": tah["t26_tur1o"], "tur2o": tah["t26_tur2o"]})
t1, t2 = tah["t26_tur1"], tah["t26_tur2"]
sonuc = {"A_ilk_masa_ayrilan": A, "B_ikinci_masa_ayrilan": B,
         "worldcover_test_uyumu": {ad: json.loads((MOD / f"{ad}_sonuc.json").read_text(encoding="utf-8"))["test"]["genel_dogruluk"] for ad in tah},
         "en_iyi_epoch": {ad: json.loads((MOD / f"{ad}_sonuc.json").read_text(encoding="utf-8"))["en_iyi_epoch"] for ad in tah},
         "tur1_tur2_degisen_oran": round(float((t1 != t2).mean()), 4),
         "sinif_alani_ha": {SINIF[i]: {"WorldCover": int((wc == i).sum() // 100), "tur1": int((t1 == i).sum() // 100),
                                       "tur2": int((t2 == i).sum() // 100)} for i in range(8)}}
(MOD / "tur2_karsilastirma.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))

with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    prof = s.profile
with rasterio.open(CIKTI / "t26_tur2_tahmin.tif", "w", **{**prof, "nodata": 255}) as d:
    d.write(t2, 1)
    d.write_colormap(1, {i: tuple(int(RENK[i][j:j + 2], 16) for j in (1, 3, 5)) for i in range(8)})

cmap = ListedColormap(RENK + ["#000000"])
fig, ax = plt.subplots(1, 4, figsize=(22, 6.2))
for a, (b, h) in zip(ax[:3], (("WorldCover 2021", wc), ("Model tur 1", t1), ("Model tur 2 (yapılaşmış masası)", t2))):
    a.imshow(np.ma.masked_equal(h, 255), cmap=cmap, vmin=0, vmax=8, interpolation="nearest"); a.set_title(b)
ax[3].imshow(t1 != t2, cmap="gray", interpolation="nearest")
ax[3].set_title(f"Tur 1 → tur 2 değişen (%{100 * sonuc['tur1_tur2_degisen_oran']:.1f})")
for a in ax: a.axis("off")
fig.legend(handles=[Patch(color=RENK[i], label=SINIF[i]) for i in range(8)], loc="lower center", ncol=8, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(KOK / "gorseller" / "05_tur1_tur2.png", dpi=110)
print("görsel kaydedildi")
