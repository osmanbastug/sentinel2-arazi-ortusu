"""18 - İkinci 2026 masası (model tur1): yapılaşmış alan odaklı ~50 kart + geniş görünüm.

Neden: Tur 1 ölçümünde yapılaşmış kartlarda hiç düzelme olmadı (3/9). Kullanıcı tespiti: "Yapılaşmış
alana uzaktan bakınca şehir olduğu belli, ama çok yaklaşınca neye baktığını bilemiyorsun." Bu yüzden her
karta 3 km x 3 km'lik geniş görünüm eklendi (lekenin sarı çizgisi + yakın görüntünün çerçevesi).

Aday piksel (sadece eğitim blokları, ilk masada karar verilmiş lekeler hariç):
  modelin ve WorldCover'ın sadece biri "yapılaşmış" diyor, ya da model yapılaşmış derken emin değil
  ya da modelin 2. tahmini yapılaşmış ve emin değil.
Lekeler, kontenjan ve eğri eşleştirmesi 15_masa26_hazirla.py ile aynı.

Çıktı: masa/kartlar.json, masa/kart/<id>.png, masa/kart/<id>_genis.png, veri/hazir26/t26_tur1_lekeler.npy
"""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa"
ESKI = KOK / "masa_2026_tur0"
(MASA / "kart").mkdir(parents=True, exist_ok=True)
AD, N_KART, EN_AZ_PX, PANEL, YAKIN, GENIS, GPANEL = "t26_tur1", 50, 20, 200, 2.0, 300, 300
YAPI = 4

SINIF = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]
RENK_BGR = np.array([[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in RENK] + [[60, 60, 60]], np.uint8)
ref = json.loads((HZ / "referans.json").read_text(encoding="utf-8"))
REF_AD, RS = ref["ad"], np.array(ref["sinif"])
mu, sap, w = (np.array(ref[k], np.float32) for k in ("mu", "sap", "w"))

y = np.load(KOK / "veri" / "hazir" / "etiket.npy")          # WorldCover
bolme = np.load(HZ / "bolme.npy")
olas = np.load(HZ / f"{AD}_olasilik.npy").astype(np.float32)
sira_m = np.argsort(-olas, 0)[:2].astype(np.uint8)
model, model2 = sira_m[0], sira_m[1]
guven = olas.max(0); del olas
H, W = y.shape

# ilk masada karar verilmiş lekeler bir daha gösterilmez
eski_kd = json.loads((ESKI / "kartlar.json").read_text(encoding="utf-8"))
eski_karar = json.loads((ESKI / "kararlar.json").read_text(encoding="utf-8"))
eski_leke = np.load(HZ / f"{eski_kd['tur']}_lekeler.npy")
kararli = np.zeros(eski_leke.max() + 1, bool)
for k in eski_kd["kartlar"]:
    if k["id"] in eski_karar:
        kararli[k["leke"]] = True
gorulmus = kararli[eski_leke]

gec = (y < 255) & (bolme == 0) & ~gorulmus
aday = gec & (((model == YAPI) != (y == YAPI)) | ((model == YAPI) & (guven < 0.6)) | ((model2 == YAPI) & (guven < 0.6)))
aday = ndimage.binary_opening(aday, structure=np.ones((3, 3)))
anahtar = np.where(aday, y.astype(np.int32) * 8 + model, -1)
leke = np.zeros((H, W), np.int32); n = 0
for k in np.unique(anahtar[anahtar >= 0]):
    lk, nk = ndimage.label(anahtar == k, structure=np.ones((3, 3)))
    leke[lk > 0] = lk[lk > 0] + n; n += nk
boy = np.bincount(leke.ravel(), minlength=n + 1)
kucuk = boy < EN_AZ_PX; kucuk[0] = True
leke[kucuk[leke]] = 0
print(f"aday piksel: {aday.sum():,} | {EN_AZ_PX}+ px homojen leke: {(~kucuk).sum():,}")

oz = np.load(HZ / "ozellik.npy", mmap_mode="r")
bilgi = []
for i, sl in enumerate(ndimage.find_objects(leke), 1):
    if sl is None:
        continue
    m = leke[sl] == i
    cok = lambda a: int(np.bincount(a[sl][m], minlength=8).argmax())
    bilgi.append(dict(leke=i, wc=cok(y), model=cok(model), model2=cok(model2), px=int(m.sum()), guven=float(guven[sl][m].mean()),
                      r0=sl[0].start, r1=sl[0].stop, c0=sl[1].start, c1=sl[1].stop))

gruplar = {}
for b in bilgi:
    gruplar.setdefault((b["wc"], b["model"]), []).append(b)
for g in gruplar.values():
    g.sort(key=lambda b: -b["px"])
agr = {k: np.sqrt(sum(b["px"] for b in g)) for k, g in gruplar.items()}
top = sum(agr.values())
kont = {k: min(len(gruplar[k]), max(1, int(round(N_KART * a / top)))) for k, a in agr.items()}
while sum(kont.values()) > N_KART:                      # küçük gruplar en az 1 aldığı için taşabilir
    k = max((k for k in kont if kont[k] > 1), key=lambda k: kont[k]); kont[k] -= 1
while sum(kont.values()) < N_KART and any(kont[k] < len(gruplar[k]) for k in kont):
    for k in sorted(kont, key=lambda k: -agr[k]):
        if kont[k] < len(gruplar[k]) and sum(kont.values()) < N_KART:
            kont[k] += 1
secilen = [b for k, g in gruplar.items() for b in g[:kont[k]]]
secilen.sort(key=lambda b: (b["r0"] // 250, b["c0"] // 250, b["r0"]))
print(f"seçilen kart: {len(secilen)} | gruplar: " +
      ", ".join(f"WC {SINIF[a]} / model {SINIF[b]}: {kont[(a, b)]}" for a, b in sorted(kont, key=lambda k: -kont[k])))

# --- görüntü hazırlığı (bant sırası: B02 B03 B04 B05 B06 B07 B08 B8A B11 B12) ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
GERCEK, YR, KENT = (0, 1, 2), (1, 2, 6), (2, 8, 9)      # BGR sırasıyla: gerçek renk; NIR yanlış renk; B12-B11-B04 (kent mor/gri)
germe = {bt: [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in bt] for d in range(6)] for bt in (GERCEK, YR, KENT)}


def kesit(d, bantlar, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, germe[bantlar][d])])


def pencere(rc, cc, boyut):
    return int(np.clip(rc - boyut // 2, 0, H - boyut)), int(np.clip(cc - boyut // 2, 0, W - boyut))


kartlar = []
ozf = oz.reshape(oz.shape[0], -1)
for no, b in enumerate(secilen, 1):
    kid = f"k{no:03d}"
    rc, cc = (b["r0"] + b["r1"]) // 2, (b["c0"] + b["c1"]) // 2
    # yakın görünüm (ilk masayla aynı düzen)
    boyut = int(np.clip(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 2.2, 64, 220))
    r0, c0 = pencere(rc, cc, boyut)
    m = (leke[r0:r0 + boyut, c0:c0 + boyut] == b["leke"]).astype(np.uint8)
    kontur, _ = cv2.findContours(cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    paneller = [kesit(d, GERCEK, r0, c0, boyut) for d in range(6)]
    paneller += [kesit(d, YR, r0, c0, boyut) for d in (2, 4)]
    paneller += [RENK_BGR[np.minimum(y[r0:r0 + boyut, c0:c0 + boyut], 8)], RENK_BGR[model[r0:r0 + boyut, c0:c0 + boyut]]]
    ARA = 4
    tuval = np.full((PANEL * 2 + 6, PANEL * 6 + ARA * 5, 3), 30, np.uint8)
    for j, p in enumerate(paneller):
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        cv2.drawContours(p, kontur, -1, (0, 0, 0), 4); cv2.drawContours(p, kontur, -1, (0, 240, 255), 2)
        r, c = divmod(j, 6)
        tuval[r * (PANEL + 6):r * (PANEL + 6) + PANEL, c * (PANEL + ARA):c * (PANEL + ARA) + PANEL] = p
    cv2.imwrite(str(MASA / "kart" / f"{kid}.png"), tuval)

    # geniş görünüm: 3 km (leke çok büyükse daha geniş), 4 panel: Şub–Mar, Haz–Tem gerçek renk, Haz–Tem kent renk, model
    gb = max(GENIS, int(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 1.8))
    g0, h0 = pencere(rc, cc, gb)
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

    def uyum(d):
        return "çok iyi uyuyor" if d < 3 else "uyuyor" if d < 8 else "zayıf uyuyor" if d < 20 else "uymuyor"

    kartlar.append(dict(
        id=kid, leke=b["leke"], wc=b["wc"], model=b["model"], px=b["px"], ha=round(b["px"] / 100, 2),
        guven=round(b["guven"], 2), olcek_m=boyut * 10, genis_m=gb * 10, egri=[round(float(v), 3) for v in X[:24]],
        oneri=[{"ref": sinif_ref[s], "ad": REF_AD[sinif_ref[s]], "sinif": int(s), "d2": round(float(sinif_d[s]), 2),
                "uyum": uyum(sinif_d[s])} for s in sira],
        ref_model=sinif_ref[b["model"]], ref_wc=sinif_ref[b["wc"]],
        yakin=bool(sinif_d[sira[1]] - sinif_d[sira[0]] < YAKIN)))

np.save(HZ / f"{AD}_lekeler.npy", leke.astype(np.int32))
(MASA / "kartlar.json").write_text(json.dumps(dict(
    tur=AD, sinif=SINIF, renk=RENK, ref_ad=REF_AD, ref_sinif=RS.tolist(), ref_medyan=ref["ndvi_medyan"],
    ref_renk=["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#f5c46b", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"],
    donemler=[a for _, a in json.loads((HZ / "donemler.json").read_text(encoding="utf-8"))], kartlar=kartlar),
    ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(kartlar)} kart | 'görüntüye dikkat': {sum(k['yakin'] for k in kartlar)} | eğri 1. öneri yapılaşmış: "
      f"{sum(k['oneri'][0]['sinif'] == YAPI for k in kartlar)}")
