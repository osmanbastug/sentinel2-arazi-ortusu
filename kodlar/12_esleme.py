"""12 - Yarım aylık yeşillik eğrileri, sınıf referansları ve makine eşleştirmesi.

1. Düzgün eğri: 60 günlük NDVI serisi 24 yarım aylık dilime (Aralık 2025 başından) indirgenir
   (dilim içi medyan); boş dilimler komşulardan doğrusal doldurulur. -> ndvi_24.npy
2. Ek özellikler (6 iki aylık kompozitten): MNDWI (su), NDBI (yapı/çıplak), parlaklık.
3. Temiz örnekler: WorldCover sınıfı 5x5 komşulukta tamamen aynı olan, eğitim bloklarındaki pikseller.
   Tarım, eğrinin tepe zamanına göre ikiye ayrılır: kışlık (tepe ocak–mayıs), yazlık (tepe haziran–ekim).
   Her referans sınıfta, kendi medyan eğrisine en yakın %50 tutulur (tipik örnekler).
4. Referans = temiz örneklerin ortalama özellik vektörü. Eşleştirme = en yakın referans
   (özellik grupları eşit ağırlıklı, sınıf-içi sapmayla ölçekli uzaklık), olasılık softmax ile.
   Doğruluk kontrolü: temiz örneklerin yarısıyla referans kur, diğer yarısında dene.

Çıktı (veri/hazir26/): ndvi_24.npy, ozellik.npy, referans.json, temiz_ornek.npy, esles_olas.npy
"""
from pathlib import Path
import json
from datetime import date

import numpy as np
from scipy import ndimage
import rasterio

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
REF_AD = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım (kışlık)", "Tarım (yazlık)", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
REF_SINIF = [0, 1, 2, 3, 3, 4, 5, 6, 7]  # referans -> haritanın 8 sınıfı
NR, NB = len(REF_AD), 24
BAS = date(2025, 12, 1)

tarihler = json.loads((HZ / "seri_tarihler.json").read_text())
gun = np.array([(date.fromisoformat(t) - BAS).days for t in tarihler])
dilim = np.minimum(gun * NB // 365, NB - 1)
ndvi = np.load(HZ / "ndvi_seri.npy", mmap_mode="r")
_, H, W = ndvi.shape

# --- 1. yarım aylık eğri ---
n24 = np.empty((NB, H, W), np.float16)
x = np.arange(NB)
for r0 in range(0, H, 100):
    blok = np.asarray(ndvi[:, r0:r0 + 100], np.float32)
    out = np.full((NB,) + blok.shape[1:], np.nan, np.float32)
    with np.errstate(all="ignore"):
        for b in range(NB):
            sec = dilim == b
            if sec.any():
                out[b] = np.nanmedian(blok[sec], axis=0)
    o2 = out.reshape(NB, -1)
    eksik = np.isnan(o2)
    for p in np.flatnonzero(eksik.any(0)):
        s = o2[:, p]; ok = ~np.isnan(s)
        o2[:, p] = np.interp(x, x[ok], s[ok], period=NB) if ok.any() else 0
    n24[:, r0:r0 + 100] = o2.reshape(out.shape)
np.save(HZ / "ndvi_24.npy", n24)
print("yarım aylık eğri hazır; dilim başına gün sayısı:", np.bincount(dilim, minlength=NB).tolist())

# --- 2. ek özellikler ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")  # 6 x 10 x H x W, yansıma
def oran(a, b):
    return (a - b) / (a + b + 1e-6)
mndwi = np.stack([oran(komp[d, 1], komp[d, 8]) for d in range(6)])
ndbi = np.stack([oran(komp[d, 8], komp[d, 6]) for d in range(6)])
parlak = np.stack([(komp[d, 0] + komp[d, 1] + komp[d, 2]) / 3 for d in range(6)])
oz = np.concatenate([n24.astype(np.float32), mndwi, ndbi, parlak]).astype(np.float32)  # 42 x H x W
GRUP = [slice(0, 24), slice(24, 30), slice(30, 36), slice(36, 42)]
w_oz = np.concatenate([np.full(g.stop - g.start, 1 / (g.stop - g.start)) for g in GRUP]).astype(np.float32)
np.save(HZ / "ozellik.npy", oz.astype(np.float16))
del mndwi, ndbi, parlak

# --- 3. temiz örnekler ---
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    wc = s.read(1)
bolme = np.load(KOK / "veri" / "hazir" / "bolme.npy")
WC_KOD = [10, 20, 30, 40, 50, 60, 80, 90]
temiz = np.full((H, W), 255, np.uint8)
tepe = n24.astype(np.float32).argmax(0)  # 0..23 ; ocak–mayıs ~ dilim 2–11, haziran–ekim ~ 12–21
for si, k in enumerate(WC_KOD):
    homojen = ndimage.uniform_filter((wc == k).astype(np.float32), 5) > 0.999
    m = homojen & (bolme == 0)
    if si == 3:
        temiz[m & (tepe >= 2) & (tepe <= 11)] = 3
        temiz[m & (tepe >= 12) & (tepe <= 21)] = 4
    else:
        temiz[m] = [0, 1, 2, None, 5, 6, 7, 8][si]
# tipik olanları tut: kendi medyan eğrisine en yakın %50
for r in range(NR):
    idx = np.flatnonzero(temiz.ravel() == r)
    if len(idx) == 0:
        continue
    e = n24.reshape(NB, -1)[:, idx].astype(np.float32)
    d = np.sqrt(((e - np.median(e, 1, keepdims=True)) ** 2).mean(0))
    temiz.ravel()[idx[d > np.median(d)]] = 255
say = np.bincount(temiz[temiz < 255], minlength=NR)
print("temiz örnek sayısı:", dict(zip(REF_AD, say.tolist())))
np.save(HZ / "temiz_ornek.npy", temiz)

# --- 4. referanslar + eşleştirme ---
rng = np.random.default_rng(0)
ozf = oz.reshape(oz.shape[0], -1)
def referans_kur(idx_listesi):
    mu = np.stack([ozf[:, i].mean(1) for i in idx_listesi])           # NR x F
    sap = np.sqrt(np.mean([ozf[:, i].var(1) for i in idx_listesi], 0)) + 1e-4  # sınıf-içi ortak sapma
    return mu, sap

def esle(X, mu, sap, T):
    # X: F x N  -> olasılık NR x N
    z = (X[None] - mu[:, :, None]) / sap[None, :, None]
    d2 = (w_oz[None, :, None] * z ** 2).sum(1)
    l = -d2 / T
    l -= l.max(0, keepdims=True)
    p = np.exp(l)
    return p / p.sum(0, keepdims=True), d2

kur, dene = [], []
for r in range(NR):
    idx = rng.permutation(np.flatnonzero(temiz.ravel() == r))[:20000]
    kur.append(idx[: len(idx) // 2]); dene.append(idx[len(idx) // 2:])
mu, sap = referans_kur(kur)
Xd = np.concatenate([ozf[:, i] for i in dene], 1)
yd = np.concatenate([np.full(len(i), r) for r, i in enumerate(dene)])
# T kalibrasyonu: denemede ortalama en yüksek olasılık ~ gerçek isabet oranı olsun
_, d2 = esle(Xd, mu, sap, 1.0)
isabet = (d2.argmin(0) == yd)
en_iyi_T, en_iyi_fark = 1.0, 9
for T in [0.25, 0.5, 1, 2, 4, 8, 16]:
    p, _ = esle(Xd, mu, sap, T)
    fark = abs(p.max(0).mean() - isabet.mean())
    if fark < en_iyi_fark:
        en_iyi_T, en_iyi_fark = T, fark
print(f"ayrılmış temiz örneklerde makine isabeti: %{100 * isabet.mean():.1f} | T={en_iyi_T}")
cm = np.zeros((NR, NR), int)
np.add.at(cm, (yd, d2.argmin(0)), 1)
for r in range(NR):
    print(f"   {REF_AD[r]:15s} isabet %{100 * cm[r, r] / max(1, cm[r].sum()):5.1f}  en çok karıştığı: "
          f"{REF_AD[np.argsort(-cm[r])[1]] if cm[r].sum() else '-'}")

# son referans: bütün temiz örneklerle
mu, sap = referans_kur([np.flatnonzero(temiz.ravel() == r) for r in range(NR)])
olas = np.empty((NR, H * W), np.float16)
for a in range(0, H * W, 500_000):
    olas[:, a:a + 500_000], _ = esle(ozf[:, a:a + 500_000], mu, sap, en_iyi_T)
np.save(HZ / "esles_olas.npy", olas.reshape(NR, H, W))

ref_json = {"ad": REF_AD, "sinif": REF_SINIF, "T": en_iyi_T,
            "dilim_baslangic": [str(date.fromordinal(BAS.toordinal() + int(b * 365 / NB))) for b in range(NB)],
            "ndvi_medyan": [], "ndvi_q25": [], "ndvi_q75": [], "temiz_sayi": say.tolist(),
            "isabet_ayrik": round(float(isabet.mean()), 4),
            "sinif_isabet": [round(cm[r, r] / max(1, cm[r].sum()), 4) for r in range(NR)],
            "karisiklik": cm.tolist(), "mu": mu.round(5).tolist(), "sap": sap.round(5).tolist(), "w": w_oz.tolist()}
for r in range(NR):
    e = n24.reshape(NB, -1)[:, np.flatnonzero(temiz.ravel() == r)[:20000]].astype(np.float32)
    q1, md, q3 = np.percentile(e, [25, 50, 75], axis=1)
    ref_json["ndvi_medyan"].append(md.round(3).tolist())
    ref_json["ndvi_q25"].append(q1.round(3).tolist())
    ref_json["ndvi_q75"].append(q3.round(3).tolist())
(HZ / "referans.json").write_text(json.dumps(ref_json, ensure_ascii=False, indent=1), encoding="utf-8")
print("Bitti.")
