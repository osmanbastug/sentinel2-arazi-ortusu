"""16 - Masa kararlarını etikete işle (tur 1).

Kural: sınıf kararı -> lekenin tamamı o sınıf; "emin değilim" / "hiçbiri" -> 255 (eğitime girmez).
Taban etiket: arındırılmış WorldCover (veri/hazir26/etiket.npy).

Ölçüm için kartların %20'si (rastgele, tohum 0, sadece sınıf kararı verilenler) ayrılır:
  etiket_tur1o.npy : ayrılan kartlar 255 (model onları hiç görmez), diğer kararlar işli  -> ölçüm modeli
  etiket_tur1.npy  : bütün kararlar işli                                                   -> son model
Ayrılan kartlarda tur0 ve tur1o tahmini kullanıcının kararıyla karşılaştırılır (17_turlari_karsilastir.py).

Çıktı: veri/hazir26/etiket_tur1.npy, etiket_tur1o.npy, masa/ayrilan_kartlar.json, masa/karar_ozeti.json
"""
from pathlib import Path
import json

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa_2026_tur0"  # ilk 2026 masası (205 kart) arşivi
AYIR = 0.2

kd = json.loads((MASA / "kartlar.json").read_text(encoding="utf-8"))
SINIF = kd["sinif"]
kartlar = {k["id"]: k for k in kd["kartlar"]}
karar = json.loads((MASA / "kararlar.json").read_text(encoding="utf-8"))
leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
y2 = np.load(HZ / "etiket.npy")

eksik = sorted(set(kartlar) - set(karar))
print(f"kart {len(kartlar)} | karar {len(karar)} | kararsız kart {len(eksik)}")

sinifli = sorted(k for k, v in karar.items() if v["karar"] == "sinif")
rng = np.random.default_rng(0)
ayrilan = sorted(rng.choice(sinifli, size=int(round(AYIR * len(sinifli))), replace=False).tolist())

# leke numarası -> hedef değer
hedef = np.full(leke.max() + 1, -1, np.int32)
hedef_o = hedef.copy()
for kid, v in karar.items():
    lno = kartlar[kid]["leke"]
    deger = v["sinif"] if v["karar"] == "sinif" else 255
    hedef[lno] = deger
    hedef_o[lno] = 255 if kid in ayrilan else deger

def isle(h):
    e = y2.copy()
    t = h[leke]
    e[t >= 0] = t[t >= 0]
    return e

e1, e1o = isle(hedef), isle(hedef_o)
np.save(HZ / "etiket_tur1.npy", e1); np.save(HZ / "etiket_tur1o.npy", e1o)
# odak: kullanıcının sınıf verdiği lekeler (eğitimde bunlardan ek parça kesilir; 06_egit ODAK=...)
np.save(HZ / "odak_tur1.npy", (hedef[leke] >= 0) & (hedef[leke] < 255))
np.save(HZ / "odak_tur1o.npy", (hedef_o[leke] >= 0) & (hedef_o[leke] < 255))

# --- özet ---
ozet = {"kart": len(kartlar), "karar_dagilimi": {}, "sinif_dagilimi": {}, "uyum": {}, "piksel": {}}
for v in karar.values():
    ozet["karar_dagilimi"][v["karar"]] = ozet["karar_dagilimi"].get(v["karar"], 0) + 1
for kid in sinifli:
    s = SINIF[karar[kid]["sinif"]]
    ozet["sinif_dagilimi"][s] = ozet["sinif_dagilimi"].get(s, 0) + 1
n = len(sinifli)
u = lambda f: sum(f(kartlar[k], karar[k]["sinif"]) for k in sinifli)
ozet["uyum"] = {
    "sinif_karari": n,
    "model_ile_ayni": u(lambda k, s: k["model"] == s),
    "worldcover_ile_ayni": u(lambda k, s: k["wc"] == s),
    "egri_1_oneri_ile_ayni": u(lambda k, s: k["oneri"][0]["sinif"] == s),
    "egri_ilk_2_oneride": u(lambda k, s: s in (o["sinif"] for o in k["oneri"])),
    "hicbiriyle_ayni_degil": u(lambda k, s: s not in (k["model"], k["wc"], k["oneri"][0]["sinif"])),
}
gecis = {}
for kid in sinifli:
    a = f"{SINIF[kartlar[kid]['wc']]} -> {SINIF[karar[kid]['sinif']]}"
    gecis[a] = gecis.get(a, 0) + 1
ozet["worldcover_den_karara"] = dict(sorted(gecis.items(), key=lambda x: -x[1]))
degisen = (e1 != y2)
ozet["piksel"] = {"etiketi_degisen": int(degisen.sum()),
                  "sinif_degisen": int((degisen & (e1 < 255) & (y2 < 255)).sum()),
                  "egitimden_cikan": int(((e1 == 255) & (y2 < 255)).sum()),
                  "egitime_giren": int(((e1 < 255) & (y2 == 255)).sum()),
                  "egitim_pikseli_tur0": int(((y2 < 255) & (np.load(HZ / "bolme.npy") == 0)).sum())}
ozet["ayrilan_kart"] = len(ayrilan)
(MASA / "ayrilan_kartlar.json").write_text(json.dumps(ayrilan, indent=1), encoding="utf-8")
(MASA / "karar_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))
