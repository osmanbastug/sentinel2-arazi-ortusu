"""27 - Son harita: bütün kararlarla eğitilmiş 3 tohumun olasılık ortalaması (topluluk).

Neden topluluk: aynı ayarla eğitim tohuma göre haritanın %8-10'unu değiştiriyor (modeller/indeks_deneyi.json).
Ölçüm burada YAPILMAZ: son modeller ayrılan kartları da gördü. Gerçek doğruluk hakem noktalarıyla ölçülür.
Tur seçimi ortam değişkeniyle: TUR (varsayılan tur3), ONCEKI (varsayılan tur2), GORSEL (varsayılan 06_son_harita.png).

Çıktı: veri/hazir26/t26_<TUR>_tahmin.npy, _olasilik.npy, _guven.npy,
       veri/cikti/t26_<TUR>_tahmin.tif, modeller/<TUR>_ozet.json, gorseller/<GORSEL>
"""
from pathlib import Path
import json, os

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

TUR = os.environ.get("TUR", "tur3")
ONCEKI = os.environ.get("ONCEKI", "tur2")
GORSEL = os.environ.get("GORSEL", "06_son_harita.png")
KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MOD = KOK / "modeller"
CIKTI = KOK / "veri" / "cikti"
kd = json.loads((KOK / "masa_2026_tur0" / "kartlar.json").read_text(encoding="utf-8"))
SINIF, RENK = kd["sinif"], kd["renk"]

ol = sum(np.load(HZ / f"t26_{TUR}_s{t}_olasilik.npy").astype(np.float32) for t in range(3)) / 3
tah = ol.argmax(0).astype(np.uint8)
guven = ol.max(0)
np.save(HZ / f"t26_{TUR}_olasilik.npy", ol.astype(np.float16)); np.save(HZ / f"t26_{TUR}_tahmin.npy", tah)
np.save(HZ / f"t26_{TUR}_guven.npy", guven.astype(np.float16))

ss = [np.load(HZ / f"t26_{TUR}_s{t}_tahmin.npy") for t in range(3)]
wc = np.load(KOK / "veri" / "hazir" / "etiket.npy")
t2 = np.load(HZ / f"t26_{ONCEKI}_tahmin.npy")
oybirligi = (ss[0] == ss[1]) & (ss[1] == ss[2])
ozet = {"tohumlar_arasi_farkli_piksel_%": [round(100 * float((ss[i] != ss[j]).mean()), 2) for i, j in ((0, 1), (0, 2), (1, 2))],
        "uc_tohum_ayni_diyen_piksel_%": round(100 * float(oybirligi.mean()), 1),
        f"{ONCEKI}_ye_gore_degisen_%": round(100 * float((tah != t2).mean()), 2),
        "worldcover_ile_ayni_%": round(100 * float((tah == wc)[wc < 255].mean()), 1),
        "sinif_alani_ha": {SINIF[i]: {"WorldCover": int((wc == i).sum() // 100), ONCEKI: int((t2 == i).sum() // 100),
                                      TUR: int((tah == i).sum() // 100),
                                      f"{TUR}_oybirligi_%": round(100 * float(oybirligi[tah == i].mean()), 1) if (tah == i).any() else None}
                           for i in range(8)}}
(MOD / f"{TUR}_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))

with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    prof = s.profile
with rasterio.open(CIKTI / f"t26_{TUR}_tahmin.tif", "w", **{**prof, "nodata": 255}) as d:
    d.write(tah, 1)
    d.write_colormap(1, {i: tuple(int(RENK[i][j:j + 2], 16) for j in (1, 3, 5)) for i in range(8)})

cmap = ListedColormap(RENK + ["#000000"])
fig, ax = plt.subplots(1, 3, figsize=(18, 6.6))
ax[0].imshow(np.ma.masked_equal(wc, 255), cmap=cmap, vmin=0, vmax=8, interpolation="nearest"); ax[0].set_title("WorldCover 2021")
ax[1].imshow(tah, cmap=cmap, vmin=0, vmax=8, interpolation="nearest"); ax[1].set_title(f"Son harita ({TUR.replace('tur', 'tur ')}, 3 modelin ortalaması)")
ax[2].imshow(oybirligi, cmap="gray", interpolation="nearest")
ax[2].set_title(f"3 model aynı sınıfı diyor (beyaz, %{ozet['uc_tohum_ayni_diyen_piksel_%']})")
for a in ax: a.axis("off")
fig.legend(handles=[Patch(color=RENK[i], label=SINIF[i]) for i in range(8)], loc="lower center", ncol=8, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(KOK / "gorseller" / GORSEL, dpi=110)
print("görsel kaydedildi")
