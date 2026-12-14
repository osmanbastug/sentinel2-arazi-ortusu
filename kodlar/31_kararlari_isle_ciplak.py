"""31 - Çıplak leke masasının kararlarını tur 3 etiketine işle -> tur 4 etiketi.

Kural (masa_ciplak ekranındaki kuralla aynı):
- sınıf kararı -> lekenin İÇİ (1 piksel aşınmış) o sınıf; kenardaki 1 piksellik halka 255 (karışık piksel, eğitime girmez)
- emin değil / hiçbiri -> lekenin tamamı 255 (yanlış "çıplak" etiketi de eğitimden çıkar)
- Daha önceki masalarda kullanıcının karar verdiği pikseller (odak_tur3) DEĞİŞTİRİLMEZ.
"not" kartları: Claude nottaki çoğunluk ifadesine göre sınıf önerdi, kullanıcı 9 Aralık'ta onayladı;
öneriler kararlar.json'a yazılır (not korunur, "oneri_onaylandi": true eklenir).

Çıktı: veri/hazir26/etiket_tur4.npy, odak_tur4.npy, masa_ciplak/karar_ozeti.json
"""
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa_ciplak"
A, C, O, T, Y, P, SU, SL = range(8)
ONAYLI_ONERI = {
    **{k: Y for k in ("c001", "c019", "c020", "c023", "c042", "c045", "c051", "c055", "c061")},
    **{k: P for k in ("c002", "c003", "c022", "c030", "c057", "c059", "c060", "c070", "c089", "c095")},
    "c017": O, "c054": T, "c063": T,
    **{k: None for k in ("c004", "c013", "c018", "c035", "c037", "c038", "c039", "c050", "c052", "c058",
                         "c062", "c084", "c087", "c088", "c090", "c094")},
}

oku = lambda p: json.loads(p.read_text(encoding="utf-8"))
kd, karar = oku(MASA / "kartlar.json"), oku(MASA / "kararlar.json")
SINIF = kd["sinif"]
for kid, s in ONAYLI_ONERI.items():
    v = karar[kid]
    if v["karar"] == "not":
        v.update({"karar": "sinif" if s is not None else "emin_degil", "sinif": s, "oneri_onaylandi": True})
eksik = [k for k, v in karar.items() if v["karar"] == "not"]
assert not eksik, f"önerisi olmayan not: {eksik}"
(MASA / "kararlar.json").write_text(json.dumps(karar, ensure_ascii=False, indent=1), encoding="utf-8")

e3 = np.load(HZ / "etiket_tur3.npy")
odak3 = np.load(HZ / "odak_tur3.npy")
leke = np.load(HZ / f"{kd['tur'].replace('_ciplak', '')}_ciplak_lekeler.npy")
e, odak = e3.copy(), odak3.copy()
korunan = 0
for k in kd["kartlar"]:
    v = karar[k["id"]]
    m = leke == k["leke"]
    korunan += int((m & odak3).sum())
    m &= ~odak3
    if v["karar"] == "sinif":
        ic = ndimage.binary_erosion(leke == k["leke"], structure=np.ones((3, 3))) & m
        e[m] = 255
        e[ic] = v["sinif"]
        odak[ic] = True
    else:
        e[m] = 255
np.save(HZ / "etiket_tur4.npy", e)
np.save(HZ / "odak_tur4.npy", odak)

ad = lambda v: SINIF[v["sinif"]] if v["karar"] == "sinif" else v["karar"]
say = {}
for k in kd["kartlar"]:
    a = ad(karar[k["id"]]); say[a] = round(say.get(a, 0) + k["ha"], 2)
ozet = {"kart": len(kd["kartlar"]), "karar_alan_ha": say,
        "piksel": {"etiketi_degisen": int((e != e3).sum()), "egitimden_cikan": int(((e == 255) & (e3 < 255)).sum()),
                   "eski_kararla_korunan": korunan,
                   "etikette_ciplak_tur3": int((e3 == P).sum()), "etikette_ciplak_tur4": int((e == P).sum())}}
(MASA / "karar_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))
