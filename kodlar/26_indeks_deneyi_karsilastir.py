"""26 - İndeks deneyi: indekssiz (84 kanal) ve indeksli (102 kanal) ölçüm modelleri, 3'er tohum.

Her model ayrılan kartlarda (hiç görmediği) kullanıcı kararıyla karşılaştırılır:
  A) ilk masanın ayrılan kartları, kararlar gözden geçirmeyle güncellenmiş (k153 emin değil -> 37 kart)
  B) ikinci masanın ayrılan 10 kartı
Aynı ayar farklı tohumla eğitilince sonuç oynar; indeks ancak fark bu oynamadan büyükse "işe yaradı" sayılır.
Not: kartlar zor/çelişkili yerlerden seçildi; sayılar haritanın genel doğruluğu değildir.

Çıktı: modeller/indeks_deneyi.json
"""
from pathlib import Path
import json, sys

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MOD = KOK / "modeller"
sys.path.insert(0, str(KOK / "kodlar"))
birlesik = __import__("24_kararlari_isle_tur3").birlesik_ilk_masa
YAPI, CIPLAK = 4, 5


def kartlar_(masa, karar):
    kd = json.loads((KOK / masa / "kartlar.json").read_text(encoding="utf-8"))
    leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
    k = {c["id"]: c for c in kd["kartlar"]}
    ayr = json.loads((KOK / masa / "ayrilan_kartlar.json").read_text(encoding="utf-8"))
    return [(leke == k[i]["leke"], karar[i]["sinif"]) for i in ayr if karar[i]["karar"] == "sinif"]


A = kartlar_("masa_2026_tur0", birlesik())
B = kartlar_("masa_2026_tur1", json.loads((KOK / "masa_2026_tur1" / "kararlar.json").read_text(encoding="utf-8")))
TUM = A + B


def olc(h, kart):
    dk = dp = pt = 0; yc = [0, 0]
    for m, s in kart:
        v = h[m]; cok = int(np.bincount(v, minlength=8).argmax())
        dk += cok == s; dp += int((v == s).sum()); pt += v.size
        if s in (YAPI, CIPLAK): yc[0] += cok == s; yc[1] += 1
    return {"kart": dk, "n": len(kart), "piksel": round(dp / pt, 3), "yapi_ciplak": f"{yc[0]}/{yc[1]}"}


sonuc = {"A_kart": len(A), "B_kart": len(B), "modeller": {}}
for grup in ("t26_tur3o", "t26_tur3io"):
    for t in range(3):
        ad = f"{grup}_s{t}"
        if not (HZ / f"{ad}_tahmin.npy").exists():
            continue
        h = np.load(HZ / f"{ad}_tahmin.npy")
        wc = json.loads((MOD / f"{ad}_sonuc.json").read_text(encoding="utf-8"))
        sonuc["modeller"][ad] = {"A": olc(h, A), "B": olc(h, B), "tum": olc(h, TUM),
                                 "wc_dogrulama_miou": wc["dogrulama"]["miou"], "en_iyi_epoch": wc["en_iyi_epoch"]}
for grup, ad in (("t26_tur3o", "indekssiz"), ("t26_tur3io", "indeksli")):
    r = [v for k, v in sonuc["modeller"].items() if k.startswith(grup + "_")]
    if r:
        tk = [x["tum"]["kart"] for x in r]; tp = [x["tum"]["piksel"] for x in r]
        sonuc[ad] = {"tohum": len(r), "tum_kart": tk, "tum_kart_ort": round(float(np.mean(tk)), 2),
                     "tum_piksel_ort": round(float(np.mean(tp)), 3), "tum_piksel_aralik": [min(tp), max(tp)],
                     "yapi_ciplak": [x["tum"]["yapi_ciplak"] for x in r]}
# topluluk: aynı ayarın 3 tohumunun olasılık ortalaması (tohum oynamasını azaltır)
tah = {}
for grup, ad in (("t26_tur3o", "indekssiz"), ("t26_tur3io", "indeksli")):
    yollar = [HZ / f"{grup}_s{t}_olasilik.npy" for t in range(3)]
    if all(p.exists() for p in yollar):
        tah[ad] = sum(np.load(p).astype(np.float32) for p in yollar).argmax(0).astype(np.uint8)
        sonuc[ad]["topluluk"] = {"A": olc(tah[ad], A), "B": olc(tah[ad], B), "tum": olc(tah[ad], TUM)}
ss = [np.load(HZ / f"t26_tur3o_s{t}_tahmin.npy") for t in range(3) if (HZ / f"t26_tur3o_s{t}_tahmin.npy").exists()]
sonuc["tohumlar_arasi_farkli_piksel_%"] = [round(100 * float((ss[i] != ss[j]).mean()), 2)
                                           for i in range(len(ss)) for j in range(i + 1, len(ss))]
if len(tah) == 2:
    sonuc["iki_topluluk_farkli_piksel_%"] = round(100 * float((tah["indekssiz"] != tah["indeksli"]).mean()), 2)
(MOD / "indeks_deneyi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in sonuc.items() if k != "modeller"}, ensure_ascii=False, indent=1))
for k, v in sonuc["modeller"].items():
    print(k, "| A", v["A"]["kart"], "/", v["A"]["n"], v["A"]["piksel"], "| B", v["B"]["kart"], "/", v["B"]["n"],
          v["B"]["piksel"], "| yapı/çıplak", v["tum"]["yapi_ciplak"], "| WC mIoU", v["wc_dogrulama_miou"])
