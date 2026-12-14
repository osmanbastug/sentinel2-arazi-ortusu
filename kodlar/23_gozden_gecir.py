"""23 - Gözden geçirme masası: ilk masada (yakın görüntüyle) verilen yapılaşmış/çıplak kararları.

Neden: Tur 2 ölçümünde ilk masanın yapılaşmış kartları inatçı kaldı (3/9). Kaçırılanların bir kısmında
model de eğri de "çıplak" diyordu. Bu kararlar uzak görünüm ve OSM eklenmeden önce verilmişti.
Seçim: ilk masada "yapılaşmış" denen ve model / WorldCover / eğri 1. önerisinden biri "çıplak" olan kartlar,
ayrıca "çıplak" denen bütün kartlar. Kart numaraları ilk masanınkiyle aynı; karta önceki karar yazılır.
Yakın ve uzak görünüm 18_masa_tur1.py ile aynı; model paneli artık tur2.

Çıktı: masa/kartlar.json, masa/kart/<id>.png, masa/kart/<id>_genis.png
"""
from pathlib import Path
import json

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa"
ESKI = KOK / "masa_2026_tur0"
(MASA / "kart").mkdir(parents=True, exist_ok=True)
MODEL, PANEL, GENIS, GPANEL, ARA = "t26_tur2", 200, 300, 300, 4
YAPI, CIPLAK = 4, 5

kd = json.loads((ESKI / "kartlar.json").read_text(encoding="utf-8"))
karar = json.loads((ESKI / "kararlar.json").read_text(encoding="utf-8"))
RENK = kd["renk"]
RENK_BGR = np.array([[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in RENK] + [[60, 60, 60]], np.uint8)
secilen = [k for k in kd["kartlar"] if karar[k["id"]].get("sinif") == CIPLAK or
           (karar[k["id"]].get("sinif") == YAPI and CIPLAK in (k["model"], k["wc"], k["oneri"][0]["sinif"]))]
print(f"gözden geçirilecek kart: {len(secilen)}")

y = np.load(KOK / "veri" / "hazir" / "etiket.npy")
model = np.load(HZ / f"{MODEL}_tahmin.npy")
guven = np.load(HZ / f"{MODEL}_olasilik.npy").max(0).astype(np.float32)
leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
H, W = y.shape
GERCEK, YR, KENT = (0, 1, 2), (1, 2, 6), (2, 8, 9)
germe = {bt: [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in bt] for d in range(6)] for bt in (GERCEK, YR, KENT)}


def kesit(d, bantlar, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, germe[bantlar][d])])


def pencere(rc, cc, boyut):
    return int(np.clip(rc - boyut // 2, 0, H - boyut)), int(np.clip(cc - boyut // 2, 0, W - boyut))


kartlar = []
for k in secilen:
    rr, cc_ = np.nonzero(leke == k["leke"])
    r_0, r_1, c_0, c_1 = rr.min(), rr.max() + 1, cc_.min(), cc_.max() + 1
    rc, cc = (r_0 + r_1) // 2, (c_0 + c_1) // 2
    boyut = int(np.clip(max(r_1 - r_0, c_1 - c_0) * 2.2, 64, 220))
    r0, c0 = pencere(rc, cc, boyut)
    m = (leke[r0:r0 + boyut, c0:c0 + boyut] == k["leke"]).astype(np.uint8)
    kontur, _ = cv2.findContours(cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    paneller = [kesit(d, GERCEK, r0, c0, boyut) for d in range(6)] + [kesit(d, YR, r0, c0, boyut) for d in (2, 4)]
    paneller += [RENK_BGR[np.minimum(y[r0:r0 + boyut, c0:c0 + boyut], 8)], RENK_BGR[model[r0:r0 + boyut, c0:c0 + boyut]]]
    tuval = np.full((PANEL * 2 + 6, PANEL * 6 + ARA * 5, 3), 30, np.uint8)
    for j, p in enumerate(paneller):
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        cv2.drawContours(p, kontur, -1, (0, 0, 0), 4); cv2.drawContours(p, kontur, -1, (0, 240, 255), 2)
        r, c = divmod(j, 6)
        tuval[r * (PANEL + 6):r * (PANEL + 6) + PANEL, c * (PANEL + ARA):c * (PANEL + ARA) + PANEL] = p
    cv2.imwrite(str(MASA / "kart" / f"{k['id']}.png"), tuval)

    gb = max(GENIS, int(max(r_1 - r_0, c_1 - c_0) * 1.8))
    g0, h0 = pencere(rc, cc, gb)
    gm = cv2.resize((leke[g0:g0 + gb, h0:h0 + gb] == k["leke"]).astype(np.uint8), (GPANEL, GPANEL), interpolation=cv2.INTER_NEAREST)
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
    cv2.imwrite(str(MASA / "kart" / f"{k['id']}_genis.png"), gtuval)

    mv = model[leke == k["leke"]]
    kartlar.append({**k, "model": int(np.bincount(mv, minlength=8).argmax()), "guven": round(float(guven[leke == k["leke"]].mean()), 2),
                    "olcek_m": boyut * 10, "genis_m": gb * 10, "onceki": karar[k["id"]]["sinif"]})

(MASA / "kartlar.json").write_text(json.dumps({**kd, "tur": kd["tur"], "model_ad": MODEL, "gozden_gecirme": True,
                                               "kartlar": kartlar}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(kartlar)} kart yazıldı | önceki: yapılaşmış {sum(k['onceki'] == YAPI for k in kartlar)}, "
      f"çıplak {sum(k['onceki'] == CIPLAK for k in kartlar)} | model tur2 çıplak diyor: {sum(k['model'] == CIPLAK for k in kartlar)}")
