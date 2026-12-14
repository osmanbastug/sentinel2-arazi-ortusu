"""24 - Gözden geçirme masasının kararlarını ilk masanın yerine işle -> tur 3 etiketi.

Gözden geçirme (23_gozden_gecir.py): ilk masanın 45 yapılaşmış/çıplak kartı uzak görünüm ve OSM ile yeniden
karara bağlandı. Bu kartlarda yeni karar eskisinin yerine geçer; ilk masanın diğer kararları aynen kalır.
Kural 16/21 ile aynı: sınıf kararı -> lekenin tamamı o sınıf; "emin değilim"/"hiçbiri"/"not" -> 255.
("not" kartlarında Claude sınıf önerir; kullanıcı onaylayınca kararlar.json'a sınıf ya da emin_degil olarak yazılır.)

Ölçüm için ayrılan kartlar YENİDEN ÇEKİLMEZ: ilk masanın 38, ikinci masanın 10 kartı aynı kalır.
Ayrılan bir kartın kararı gözden geçirmede değiştiyse ölçümde yeni karar doğru cevap sayılır;
"emin değil"e döndüyse ölçümden düşer.

  etiket_tur3o.npy : ayrılan kartlar 255 -> ölçüm modelleri
  etiket_tur3.npy  : bütün kararlar        -> son model

Çıktı: veri/hazir26/etiket_tur3(o).npy, odak_tur3(o).npy, masa_2026_gozden/karar_ozeti.json
"""
from pathlib import Path
import json, shutil

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
M1, M2, GG = KOK / "masa_2026_tur0", KOK / "masa_2026_tur1", KOK / "masa_2026_gozden"

# gözden geçirme masasını arşivle (masa/ klasörü bir sonraki masada üzerine yazılır)
if not GG.exists():
    shutil.copytree(KOK / "masa", GG)


def oku(p):
    return json.loads(p.read_text(encoding="utf-8"))


def birlesik_ilk_masa():
    """İlk masanın kararları, gözden geçirilen kartlarda yeni kararla."""
    k = oku(M1 / "kararlar.json")
    k.update(oku(GG / "kararlar.json"))
    return k


if __name__ == "__main__":
    y = np.load(HZ / "etiket.npy")
    kesik = {}
    for masa, karar in ((M1, birlesik_ilk_masa()), (M2, oku(M2 / "kararlar.json"))):
        kd = oku(masa / "kartlar.json")
        kartlar = {k["id"]: k for k in kd["kartlar"]}
        ayrilan = set(oku(masa / "ayrilan_kartlar.json"))
        leke = np.load(HZ / f"{kd['tur']}_lekeler.npy")
        h = np.full(leke.max() + 1, -1, np.int32); ho = h.copy()
        for kid, v in karar.items():
            d = v["sinif"] if v["karar"] == "sinif" else 255
            h[kartlar[kid]["leke"]] = d
            ho[kartlar[kid]["leke"]] = 255 if kid in ayrilan else d
        kesik[masa.name] = (h[leke], ho[leke])

    e, eo = y.copy(), y.copy()
    odak, odak_o = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
    for t, to in kesik.values():          # sıra: ilk masa, sonra ikinci masa (lekeleri çakışmıyor)
        e[t >= 0] = t[t >= 0]; eo[to >= 0] = to[to >= 0]
        odak |= (t >= 0) & (t < 255); odak_o |= (to >= 0) & (to < 255)
    np.save(HZ / "etiket_tur3.npy", e); np.save(HZ / "etiket_tur3o.npy", eo)
    np.save(HZ / "odak_tur3.npy", odak); np.save(HZ / "odak_tur3o.npy", odak_o)

    e2 = np.load(HZ / "etiket_tur2.npy")
    gk, eski = oku(GG / "kararlar.json"), oku(M1 / "kararlar.json")
    SINIF = oku(M1 / "kartlar.json")["sinif"]
    ad = lambda v: SINIF[v["sinif"]] if v["karar"] == "sinif" else v["karar"]
    gecis = {}
    for kid, v in gk.items():
        a = f"{ad(eski[kid])} -> {ad(v)}"
        gecis[a] = gecis.get(a, 0) + 1
    ayr1 = oku(M1 / "ayrilan_kartlar.json")
    ozet = {"gozden_gecirilen": len(gk), "gecis": dict(sorted(gecis.items(), key=lambda x: -x[1])),
            "ayrilan_kartlarda_degisen": {k: f"{ad(eski[k])} -> {ad(gk[k])}" for k in ayr1 if k in gk and ad(eski[k]) != ad(gk[k])},
            "piksel": {"tur2_ye_gore_etiketi_degisen": int((e != e2).sum()),
                       "egitimden_cikan": int(((e == 255) & (e2 < 255)).sum())}}
    (GG / "karar_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
