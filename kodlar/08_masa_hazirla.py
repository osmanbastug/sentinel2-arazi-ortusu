"""08 - İnceleme masası için aday lekeleri seç ve her biri için kart görseli üret.

Seçim (makine yapar, insan sadece seçilenlere bakar):
1. Aday piksel: model != WorldCover YA DA model emin değil (< %60). Sadece EĞİTİM bloklarında,
   çünkü düzeltilen etiketler bir sonraki eğitimde kullanılacak.
2. İnce şeritleri ele: 3x3 morfolojik açma. 10 m'de tarla kenarı / yol kenarı pikselleri karışık
   piksel; bunlar anlamlı hata değil, insana gösterilmez.
3. Bitişik pikselleri leke yap, 20 pikselden (0,2 ha) küçükleri at.
4. Her lekeye WorldCover'ın ve modelin çoğunluk sınıfı. (WC, model) çiftlerine göre grupla;
   her çifte toplam alanının karekökü oranında kontenjan ver (büyük çift çok, küçük çift de
   temsil edilsin), çift içinde en büyük lekeler önce. Toplam ~200 kart.

Kart görseli: lekenin çevresi; 4 mevsim gerçek renk + yaz yanlış renk + WorldCover + model.
Leke sarı çizgiyle çevrili. Ayrıca lekenin 4 tarihteki ortalama NDVI'ı (bitki yeşilliği eğrisi).

Çıktı: masa/kartlar.json, masa/kart/<id>.png, veri/hazir/tur0_lekeler.npy (leke numarası rasterı)
"""
from pathlib import Path
import json

import cv2
import numpy as np
import rasterio
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HAZIR = KOK / "veri" / "hazir"
MASA = KOK / "masa"
(MASA / "kart").mkdir(parents=True, exist_ok=True)
AD = "tur0"
N_KART = 200
EN_AZ_PX = 20
PANEL = 240

ist = json.loads((HAZIR / "istatistik.json").read_text(encoding="utf-8"))
SINIF = ist["sinif_ad"]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]
RENK_BGR = np.array([[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in RENK], np.uint8)
TARIHLER = ist["tarihler"]

y = np.load(HAZIR / "etiket.npy")
bolme = np.load(HAZIR / "bolme.npy")
olas = np.load(HAZIR / f"{AD}_olasilik.npy").astype(np.float32)
tahmin = olas.argmax(0).astype(np.uint8)
guven = olas.max(0)
del olas

# --- 1-3: aday lekeler ---
gecerli = (y < 255) & (bolme == 0)
aday = gecerli & ((tahmin != y) | (guven < 0.6))
aday_acik = ndimage.binary_opening(aday, structure=np.ones((3, 3)))
leke, n = ndimage.label(aday_acik, structure=np.ones((3, 3)))
boy = np.bincount(leke.ravel(), minlength=n + 1)
kucuk = boy < EN_AZ_PX
kucuk[0] = True
leke[kucuk[leke]] = 0
print(f"aday piksel (eğitim bloklarında): {aday.sum():,} | açma sonrası: {aday_acik.sum():,} | "
      f"{EN_AZ_PX}+ px leke: {(~kucuk).sum():,}")

nesneler = ndimage.find_objects(leke)
bilgi = []
for i, sl in enumerate(nesneler, 1):
    if sl is None:
        continue
    m = leke[sl] == i
    wc = np.bincount(y[sl][m], minlength=len(SINIF)).argmax()
    md = np.bincount(tahmin[sl][m], minlength=len(SINIF)).argmax()
    bilgi.append(dict(leke=i, wc=int(wc), model=int(md), px=int(m.sum()), guven=float(guven[sl][m].mean()),
                      r0=sl[0].start, r1=sl[0].stop, c0=sl[1].start, c1=sl[1].stop))

# --- 4: kontenjanlı seçim ---
gruplar = {}
for b in bilgi:
    gruplar.setdefault((b["wc"], b["model"]), []).append(b)
for g in gruplar.values():
    g.sort(key=lambda b: -b["px"])
agirlik = {k: np.sqrt(sum(b["px"] for b in g)) for k, g in gruplar.items()}
toplam = sum(agirlik.values())
kontenjan = {k: min(len(gruplar[k]), max(2, int(round(N_KART * a / toplam)))) for k, a in agirlik.items()}
# toplamı N_KART'a yaklaştır: artan yeri büyük gruplara dağıt
while sum(kontenjan.values()) < N_KART and any(kontenjan[k] < len(gruplar[k]) for k in kontenjan):
    for k in sorted(kontenjan, key=lambda k: -agirlik[k]):
        if kontenjan[k] < len(gruplar[k]) and sum(kontenjan.values()) < N_KART:
            kontenjan[k] += 1
secilen = [b for k, g in gruplar.items() for b in g[:kontenjan[k]]]
secilen.sort(key=lambda b: (b["r0"] // 250, b["c0"] // 250, b["r0"]))  # yakın lekeler art arda gelsin
print(f"seçilen kart: {len(secilen)} | kapsadığı piksel: {sum(b['px'] for b in secilen):,} "
      f"(tüm {EN_AZ_PX}+ px lekelerin %{100 * sum(b['px'] for b in secilen) / max(1, sum(b['px'] for b in bilgi)):.0f}'i)")
for (w, m), k in sorted(kontenjan.items(), key=lambda kv: -kv[1]):
    print(f"   WC {SINIF[w]:12s} -> model {SINIF[m]:12s}: {k:3d} kart / {len(gruplar[(w, m)])} leke")

# --- kart görselleri ---
yigin = []
for t in TARIHLER:
    with rasterio.open(KOK / "veri" / "s2" / f"{t}.tif") as s:
        yigin.append(s.read([1, 2, 3, 7]).astype(np.float32))  # B02 B03 B04 B08
H, W = y.shape


def ger(a, lo, hi):
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


sinir = {}
for ti, a in enumerate(yigin):
    sinir[ti] = [np.percentile(a[b][a[b] > 0], [2, 98]) for b in range(4)]
ndvi = [(a[3] - a[2]) / (a[3] + a[2] + 1e-6) for a in yigin]

# sınıfların tipik NDVI eğrisi (eğitim bloklarında, WorldCover etiketine göre medyan) — kartta referans çizgi
tipik = {}
for k in range(len(SINIF)):
    m = gecerli & (y == k)
    if m.sum() > 500:
        tipik[SINIF[k]] = [round(float(np.median(nd[m])), 3) for nd in ndvi]


def kirp(img, r0, r1, c0, c1):
    out = np.zeros((r1 - r0, c1 - c0) + img.shape[2:], img.dtype)
    rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
    out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = img[rr0:rr1, cc0:cc1]
    return out


kartlar = []
for no, b in enumerate(secilen, 1):
    kid = f"k{no:03d}"
    boyut = int(np.clip(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 1.8, 64, 220))
    rc, cc = (b["r0"] + b["r1"]) // 2, (b["c0"] + b["c1"]) // 2
    # pencereyi alanın içinde tut (kenardaki lekelerde boş/yanlış dolgu olmasın)
    r0 = int(np.clip(rc - boyut // 2, 0, H - boyut))
    c0 = int(np.clip(cc - boyut // 2, 0, W - boyut))
    r1, c1 = r0 + boyut, c0 + boyut
    m = kirp((leke == b["leke"]).astype(np.uint8), r0, r1, c0, c1)
    m_b = cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    kontur, _ = cv2.findContours(m_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    paneller = []
    for ti, a in enumerate(yigin):
        sb = sinir[ti]
        rgb = np.dstack([ger(kirp(a[2 - j], r0, r1, c0, c1), *sb[2 - j]) for j in range(3)])  # R G B
        paneller.append(rgb[..., ::-1])  # BGR
    a = yigin[2]  # yaz yanlış renk: NIR, R, G
    yr = np.dstack([ger(kirp(a[k], r0, r1, c0, c1), *sinir[2][k]) for k in (3, 2, 1)])
    paneller.append(yr[..., ::-1])
    paneller.append(RENK_BGR[np.minimum(kirp(y, r0, r1, c0, c1), 7)])
    paneller.append(RENK_BGR[kirp(tahmin, r0, r1, c0, c1)])

    karo = []
    for p in paneller:
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        cv2.drawContours(p, kontur, -1, (0, 0, 0), 4)
        cv2.drawContours(p, kontur, -1, (0, 240, 255), 2)
        karo.append(p)
    bos = np.full_like(karo[0], 30)
    ust = np.hstack(karo[:4])
    alt = np.hstack([karo[4], karo[5], karo[6], bos])
    ok, buf = cv2.imencode(".png", np.vstack([ust, np.full((6, ust.shape[1], 3), 30, np.uint8), alt]))
    (MASA / "kart" / f"{kid}.png").write_bytes(buf.tobytes())

    mm = leke == b["leke"]
    kartlar.append(dict(id=kid, leke=b["leke"], wc=b["wc"], model=b["model"], px=b["px"],
                        ha=round(b["px"] / 100, 2), guven=round(b["guven"], 2),
                        olcek_m=boyut * 10, ndvi=[round(float(nd[mm].mean()), 3) for nd in ndvi]))

np.save(HAZIR / f"{AD}_lekeler.npy", leke.astype(np.int32))
(MASA / "kartlar.json").write_text(json.dumps(dict(
    tur=AD, sinif=SINIF, renk=RENK, tarihler=TARIHLER, tipik_ndvi=tipik, kartlar=kartlar),
    ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(kartlar)} kart yazıldı -> {MASA}")
