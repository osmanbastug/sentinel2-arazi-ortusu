"""30 - Çıplak leke masası (tur 3 sonrası).

Neden: Hakem ölçümünde son haritanın "çıplak" dediği yerlerin yalnızca ~%14'ü gerçekten çıplak çıktı
(UA 0,14). Hatalı noktaların çoğu büyük lekelerde. Haritadaki çıplak alanının %80'i, 100 pikselden
(1 ha) büyük ~100 lekede. Bu lekelerin altında WorldCover da çoğunlukla "çıplak" diyor. Model öğretmeni kopyalamış.

Leke: son haritada (t26_tur3) çıplak olan, birbirine değen pikseller (8 komşu), en az 100 piksel.
Bütün alandan seçilir (son model zaten bütün blokları görüyor; doğruluğu yeni hakem örneği ölçecek).
Karar, işlenirken lekenin İÇİNE uygulanır: kenardaki 1 piksellik halka (karışık piksel) eğitimden çıkarılır.

Çıktı: masa_ciplak/kartlar.json, masa_ciplak/kart/<id>.png, <id>_genis.png, veri/hazir26/t26_tur3_ciplak_lekeler.npy
"""
from pathlib import Path
import json, shutil

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa_ciplak"
if (MASA / "kararlar.json").exists():
    raise SystemExit("masa_ciplak/kararlar.json var: kararlar verilmiş masa yeniden üretilmez.")
(MASA / "kart").mkdir(parents=True, exist_ok=True)
AD, EN_AZ_PX, PANEL, YAKIN, GENIS, GPANEL, CIPLAK = "t26_tur3", 100, 200, 2.0, 300, 300, 5

SINIF = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]
RENK_BGR = np.array([[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in RENK] + [[60, 60, 60]], np.uint8)
ref = json.loads((HZ / "referans.json").read_text(encoding="utf-8"))
REF_AD, RS = ref["ad"], np.array(ref["sinif"])
mu, sap, w = (np.array(ref[k], np.float32) for k in ("mu", "sap", "w"))

y = np.load(KOK / "veri" / "hazir" / "etiket.npy")          # WorldCover
model = np.load(HZ / f"{AD}_tahmin.npy")
olas = np.load(HZ / f"{AD}_olasilik.npy").astype(np.float32)
guven = olas.max(0); del olas
H, W = model.shape
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    tr, crs = s.transform, s.crs
donus = Transformer.from_crs(crs, 4326, always_xy=True)

leke, n = ndimage.label(model == CIPLAK, structure=np.ones((3, 3)))
boy = np.bincount(leke.ravel(), minlength=n + 1)
kucuk = boy < EN_AZ_PX; kucuk[0] = True
leke[kucuk[leke]] = 0
print(f"çıplak piksel: {(model == CIPLAK).sum():,} | {EN_AZ_PX}+ px leke: {(~kucuk).sum()} | kapsanan: {(leke > 0).sum() / (model == CIPLAK).sum():.0%}")

oz = np.load(HZ / "ozellik.npy", mmap_mode="r")
bilgi = []
for i, sl in enumerate(ndimage.find_objects(leke), 1):
    if sl is None:
        continue
    m = leke[sl] == i
    wcc = np.bincount(np.minimum(y[sl][m], 8), minlength=9)[:8]
    bilgi.append(dict(leke=i, wc=int(wcc.argmax()), px=int(m.sum()), guven=float(guven[sl][m].mean()),
                      r0=sl[0].start, r1=sl[0].stop, c0=sl[1].start, c1=sl[1].stop))
bilgi.sort(key=lambda b: (b["r0"] // 250, b["c0"] // 250, b["r0"]))

komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
GERCEK, YR, KENT = (0, 1, 2), (1, 2, 6), (2, 8, 9)
germe = {bt: [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in bt] for d in range(6)] for bt in (GERCEK, YR, KENT)}


def kesit(d, bantlar, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, germe[bantlar][d])])


def pencere(rc, cc, boyut):
    return int(np.clip(rc - boyut // 2, 0, H - boyut)), int(np.clip(cc - boyut // 2, 0, W - boyut))


def uyum(d):
    return "çok iyi uyuyor" if d < 3 else "uyuyor" if d < 8 else "zayıf uyuyor" if d < 20 else "uymuyor"


kartlar = []
ozf = oz.reshape(oz.shape[0], -1)
for no, b in enumerate(bilgi, 1):
    kid = f"c{no:03d}"
    rc, cc = (b["r0"] + b["r1"]) // 2, (b["c0"] + b["c1"]) // 2
    boyut = int(np.clip(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 1.6, 64, 400))
    r0, c0 = pencere(rc, cc, boyut)
    m = (leke[r0:r0 + boyut, c0:c0 + boyut] == b["leke"]).astype(np.uint8)
    kontur, _ = cv2.findContours(cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ara = cv2.INTER_AREA if boyut > PANEL else cv2.INTER_NEAREST
    paneller = [kesit(d, GERCEK, r0, c0, boyut) for d in range(6)]
    paneller += [kesit(d, YR, r0, c0, boyut) for d in (2, 4)]
    paneller += [RENK_BGR[np.minimum(y[r0:r0 + boyut, c0:c0 + boyut], 8)], RENK_BGR[model[r0:r0 + boyut, c0:c0 + boyut]]]
    ARA = 4
    tuval = np.full((PANEL * 2 + 6, PANEL * 6 + ARA * 5, 3), 30, np.uint8)
    for j, p in enumerate(paneller):
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=ara if j < 8 else cv2.INTER_NEAREST)
        cv2.drawContours(p, kontur, -1, (0, 0, 0), 4); cv2.drawContours(p, kontur, -1, (0, 240, 255), 2)
        r, c = divmod(j, 6)
        tuval[r * (PANEL + 6):r * (PANEL + 6) + PANEL, c * (PANEL + ARA):c * (PANEL + ARA) + PANEL] = p
    cv2.imwrite(str(MASA / "kart" / f"{kid}.png"), tuval)

    gb = max(GENIS, int(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 2.5))
    g0, h0 = pencere(rc, cc, min(gb, H))
    gb = min(gb, H)
    gm = (leke[g0:g0 + gb, h0:h0 + gb] == b["leke"]).astype(np.uint8)
    gm = cv2.resize(gm, (GPANEL, GPANEL), interpolation=cv2.INTER_NEAREST)
    gkontur, _ = cv2.findContours(gm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    o = GPANEL / gb
    cer = (int((c0 - h0) * o), int((r0 - g0) * o), int((c0 - h0 + boyut) * o), int((r0 - g0 + boyut) * o))
    gp = [kesit(1, GERCEK, g0, h0, gb), kesit(3, GERCEK, g0, h0, gb), kesit(3, KENT, g0, h0, gb), RENK_BGR[model[g0:g0 + gb, h0:h0 + gb]]]
    gtuval = np.full((GPANEL, GPANEL * 4 + ARA * 3, 3), 30, np.uint8)
    for j, p in enumerate(gp):
        p = cv2.resize(np.ascontiguousarray(p), (GPANEL, GPANEL), interpolation=cv2.INTER_AREA if gb > GPANEL else cv2.INTER_NEAREST)
        cv2.rectangle(p, cer[:2], cer[2:], (255, 255, 255), 1)
        cv2.drawContours(p, gkontur, -1, (0, 0, 0), 3); cv2.drawContours(p, gkontur, -1, (0, 240, 255), 1)
        gtuval[:, j * (GPANEL + ARA):j * (GPANEL + ARA) + GPANEL] = p
    cv2.imwrite(str(MASA / "kart" / f"{kid}_genis.png"), gtuval)

    pix = np.flatnonzero((leke == b["leke"]).ravel())
    X = np.asarray(ozf[:, pix], np.float32).mean(1)
    d2 = (w * ((X[None] - mu) / sap) ** 2).sum(1)
    sinif_ref = [int(np.flatnonzero(RS == s)[np.argmin(d2[RS == s])]) for s in range(8)]
    sinif_d = np.array([d2[r] for r in sinif_ref])
    sira = np.argsort(sinif_d)[:2]
    x, yy = tr * (cc + 0.5, rc + 0.5)
    lon, lat = donus.transform(x, yy)
    kartlar.append(dict(
        id=kid, leke=b["leke"], wc=b["wc"], model=CIPLAK, px=b["px"], ha=round(b["px"] / 100, 2),
        guven=round(b["guven"], 2), olcek_m=boyut * 10, genis_m=gb * 10, egri=[round(float(v), 3) for v in X[:24]],
        enlem=round(lat, 6), boylam=round(lon, 6),
        oneri=[{"ref": sinif_ref[s], "ad": REF_AD[sinif_ref[s]], "sinif": int(s), "d2": round(float(sinif_d[s]), 2),
                "uyum": uyum(sinif_d[s])} for s in sira],
        yakin=bool(sinif_d[sira[1]] - sinif_d[sira[0]] < YAKIN)))

np.save(HZ / f"{AD}_ciplak_lekeler.npy", leke.astype(np.int32))
(MASA / "kartlar.json").write_text(json.dumps(dict(
    tur=AD + "_ciplak", baslik="Arazi örtüsü 2026 · çıplak leke masası", ciplak_masasi=True,
    sinif=SINIF, renk=RENK, ref_ad=REF_AD, ref_sinif=RS.tolist(), ref_medyan=ref["ndvi_medyan"],
    ref_renk=["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#f5c46b", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"],
    donemler=[a for _, a in json.loads((HZ / "donemler.json").read_text(encoding="utf-8"))], kartlar=kartlar),
    ensure_ascii=False, indent=1), encoding="utf-8")
for f in ("masa.html", "rehber.html", "rehber_veri.json"):
    shutil.copy2(KOK / "masa" / f, MASA / f)
if not (MASA / "rehber").exists():
    shutil.copytree(KOK / "masa" / "rehber", MASA / "rehber")
print(f"{len(kartlar)} kart | toplam {sum(k['ha'] for k in kartlar):.0f} ha | WC çoğunluğu: " +
      str({SINIF[s]: sum(k['wc'] == s for k in kartlar) for s in range(8) if any(k['wc'] == s for k in kartlar)}) +
      f" | eğri 1. öneri çıplak: {sum(k['oneri'][0]['sinif'] == CIPLAK for k in kartlar)}")
