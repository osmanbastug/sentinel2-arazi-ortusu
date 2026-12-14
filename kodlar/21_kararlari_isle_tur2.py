"""21 - İkinci masanın (yapılaşmış odaklı, model tur1'den) kararlarını etikete işle -> tur 2.

Kural 16 ile aynı: sınıf kararı -> lekenin tamamı o sınıf; "emin değilim"/"hiçbiri" -> 255.
Ölçüm için ikinci masanın sınıf kararlı kartlarının %20'si ayrılır (tohum 0).

  etiket_tur2o.npy : taban etiket_tur1o (ilk masanın 38 ayrılmış kartı da 255) + ikinci masa (ayrılanlar 255)
                     -> ölçüm modeli; hem ilk masanın 38 kartında hem ikinci masanın ayrılanlarında
                        hiç görülmemiş kartlarla tur1o ile karşılaştırılır.
  etiket_tur2.npy  : taban etiket_tur1 (ilk masanın bütün kararları) + ikinci masanın bütün kararları -> son model

Çıktı: veri/hazir26/etiket_tur2.npy, etiket_tur2o.npy, odak_tur2.npy, odak_tur2o.npy,
       masa/ayrilan_kartlar.json, masa/karar_ozeti.json
"""
from pathlib import Path
import json

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa_2026_tur1"  # ikinci masa (50 kart) arşivi
ESKI = KOK / "masa_2026_tur0"
AYIR = 0.2

kd = json.loads((MASA / "kartlar.json").read_text(encoding="utf-8"))
SINIF = kd["sinif"]
kartlar = {k["id"]: k for k in kd["kartlar"]}
karar = json.loads((MASA / "kararlar.json").read_text(encoding="utf-8"))
leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
y1, y1o = np.load(HZ / "etiket_tur1.npy"), np.load(HZ / "etiket_tur1o.npy")
wc = np.load(KOK / "veri" / "hazir" / "etiket.npy")
print(f"kart {len(kartlar)} | karar {len(karar)} | kararsız {len(set(kartlar) - set(karar))}")

sinifli = sorted(k for k, v in karar.items() if v["karar"] == "sinif")
rng = np.random.default_rng(0)
ayrilan = sorted(rng.choice(sinifli, size=int(round(AYIR * len(sinifli))), replace=False).tolist())

hedef = np.full(leke.max() + 1, -1, np.int32)
hedef_o = hedef.copy()
for kid, v in karar.items():
    lno = kartlar[kid]["leke"]
    deger = v["sinif"] if v["karar"] == "sinif" else 255
    hedef[lno] = deger
    hedef_o[lno] = 255 if kid in ayrilan else deger


def isle(taban, h):
    e = taban.copy()
    t = h[leke]
    e[t >= 0] = t[t >= 0]
    return e


e2, e2o = isle(y1, hedef), isle(y1o, hedef_o)
np.save(HZ / "etiket_tur2.npy", e2); np.save(HZ / "etiket_tur2o.npy", e2o)

# odak = iki masanın sınıf kararlı lekeleri (ölçüm modelinde ayrılanlar hariç)
odak1, odak1o = np.load(HZ / "odak_tur1.npy"), np.load(HZ / "odak_tur1o.npy")
yeni = (hedef[leke] >= 0) & (hedef[leke] < 255)
yeni_o = (hedef_o[leke] >= 0) & (hedef_o[leke] < 255)
np.save(HZ / "odak_tur2.npy", odak1 | yeni)
np.save(HZ / "odak_tur2o.npy", odak1o | yeni_o)

ozet = {"kart": len(kartlar), "karar_dagilimi": {}, "sinif_dagilimi": {}}
for v in karar.values():
    ozet["karar_dagilimi"][v["karar"]] = ozet["karar_dagilimi"].get(v["karar"], 0) + 1
for kid in sinifli:
    s = SINIF[karar[kid]["sinif"]]
    ozet["sinif_dagilimi"][s] = ozet["sinif_dagilimi"].get(s, 0) + 1
u = lambda f: sum(f(kartlar[k], karar[k]["sinif"]) for k in sinifli)
ozet["uyum"] = {"sinif_karari": len(sinifli),
                "model_tur1_ile_ayni": u(lambda k, s: k["model"] == s),
                "worldcover_ile_ayni": u(lambda k, s: k["wc"] == s),
                "egri_1_oneri_ile_ayni": u(lambda k, s: k["oneri"][0]["sinif"] == s)}
gecis = {}
for kid in sinifli:
    a = f"WC {SINIF[kartlar[kid]['wc']]} / model {SINIF[kartlar[kid]['model']]} -> {SINIF[karar[kid]['sinif']]}"
    gecis[a] = gecis.get(a, 0) + 1
ozet["gecis"] = dict(sorted(gecis.items(), key=lambda x: -x[1]))
ozet["piksel"] = {"etiketi_degisen_tur1e_gore": int((e2 != y1).sum())}
ozet["ayrilan_kart"] = ayrilan
(MASA / "ayrilan_kartlar.json").write_text(json.dumps(ayrilan, indent=1), encoding="utf-8")
(MASA / "karar_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))
