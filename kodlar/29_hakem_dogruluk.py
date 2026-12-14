"""29 - Hakem doğruluğu: bizim harita ve WorldCover, aynı 480 kör noktayla.

Varsayılan: ilk örnek (hakem, tur 3). İkinci örnek (son rakam, tur 4): HAKEM_AD=hakem2

Tahmin (Olofsson vd. 2014): örnek, son haritanın sınıflarına göre tabakalı. Her tabakanın ağırlığı
W_h = tabaka piksel sayısı / toplam. Her iki harita için de aynı genel tahminci kullanılır:
  oran = sum_h W_h * (tabakadaki noktalarda olayın oranı)
Genel doğruluk, kullanıcı doğruluğu (UA = haritada X denen yerin gerçekte X olma oranı),
üretici doğruluğu (PA = gerçekte X olan yerin haritada X bulunma oranı) ve düzeltilmiş alanlar.
%95 güven aralıkları: tabaka içinde 2000 tekrarlı bootstrap.

İki okuma:
  KESIN : yalnızca tek sınıf verilen noktalar. not / hiçbiri / emin değil dışarıda.
  ESNEK : ek olarak, not yazılan noktalarda kullanıcının notunda açıkça andığı sınıflar aday kümesi olur;
          haritanın sınıfı kümedeyse doğru sayılır. Küme çıkarılamayan notlar yine dışarıda.
          Aday kümeleri Claude'un nottan okumasıdır: ONAYLI=False iken sonuç geçici etiketlenir.
Çıktı: modeller/<HAKEM_AD>_dogruluk.json
"""
from pathlib import Path
import json
import os
import numpy as np

KOK = Path(__file__).resolve().parents[1]
AD = os.environ.get("HAKEM_AD", "hakem")
BIZ = {"hakem": "tur3", "hakem2": "tur4"}[AD]
# Kullanıcı tüm aday kümelerini onayladı: hakem 9 Aralık, hakem2 10 Aralık
ONAYLI = {"hakem": True, "hakem2": True}[AD]
n = json.loads((KOK / "veri" / AD / "noktalar.json").read_text(encoding="utf-8"))
k = json.loads((KOK / AD / "kararlar.json").read_text(encoding="utf-8"))
S = n["sinif"]
A, C, O, T, Y, P, SU, SL = range(8)
# Not yazılan noktalar: notta açıkça anılan sınıflar. None = nottan küme çıkarılamadı.
# "tam ortası" = kıyıdaki bölmeli havuzların ortası -> Su ya da Sulak alan (kullanıcı onayladı, 9 Aralık).
ADAY = {
    "h024": None, "h029": {T, P}, "h037": {SL, P}, "h040": {SU, SL}, "h046": {A, C}, "h051": {P, O},
    "h059": None, "h062": {SU, SL}, "h066": {SU, SL}, "h073": {A, C}, "h077": {T, Y}, "h079": {SU, SL},
    "h083": {T}, "h087": {SU, SL}, "h088": None, "h089": {A, T}, "h093": {A, Y}, "h096": {P, O},
    "h104": {P, Y, O}, "h111": {Y, A}, "h112": {Y}, "h117": {A, Y}, "h144": {SU, SL}, "h147": {SU, SL},
    "h148": {Y, T}, "h169": None, "h170": None, "h173": {T}, "h176": {SL, SU}, "h179": {T, A},
    "h186": {SU, SL}, "h192": {SU, A}, "h202": {SU, Y}, "h213": {T, Y}, "h215": {Y}, "h218": None,
    "h232": {Y, T}, "h265": {SL, P}, "h272": {SU, SL}, "h276": {T, Y}, "h283": {SU, SL}, "h284": {T, Y},
    "h289": {SU, SL}, "h298": {Y, A}, "h315": {P}, "h321": {Y}, "h326": None, "h349": {P, O},
    "h353": None, "h363": {T}, "h364": {P}, "h366": {SU, SL}, "h368": None, "h371": {SU},
    "h390": {SU, SL}, "h396": {Y}, "h402": {T, Y}, "h407": {T}, "h414": {Y}, "h417": {T, Y},
    "h420": {T}, "h424": None, "h431": {T, Y}, "h453": {O}, "h461": {SU, SL}, "h471": None, "h477": {SU, SL},
}
# İkinci örnek (n001-n480). Harita sonucuna bakılmadan, ilk örnekteki emsallerle yazıldı (10 Aralık).
# Notta çoğunluk açıkça söylenmişse tek sınıf (çoğunluk kuralı); "tarla ama ekiliyor mu belli değil" = {T, P} (h029).
# TUZ: "tuz var" notları. Havuz kuralının devamı olarak {SU, SL}; kullanıcı onayladı, 10 Aralık.
TUZ = ["n047", "n144", "n237", "n258", "n295", "n323", "n336", "n346", "n395", "n443", "n480"]
ADAY2 = {
    "n006": {T, P}, "n014": {O}, "n016": {C, O}, "n018": {O}, "n019": {SU, Y, A}, "n025": {Y}, "n026": {Y},
    "n027": {Y}, "n030": {C, Y}, "n031": {P}, "n035": {T, P}, "n036": {A}, "n044": {A, O, C}, "n045": {T, A},
    "n060": {Y, P, C}, "n061": {C, O, P}, "n066": {O}, "n077": {SL}, "n079": {P}, "n098": {SU, SL},
    "n105": {SU, SL}, "n117": {Y}, "n125": {T, P}, "n134": {SU, SL}, "n161": {T}, "n166": {T}, "n169": {O},
    "n175": {SU, SL}, "n185": {C}, "n252": {Y, P}, "n354": {SU, SL}, "n355": {SU, SL}, "n357": {O, C},
    "n371": {T, Y}, "n375": {Y, A}, "n468": {A},
}
if AD == "hakem2":
    ADAY = {**ADAY2, **({} if os.environ.get("TUZSUZ") else {i: {SU, SL} for i in TUZ})}
nok = n["noktalar"]
tab = np.array([p["tabaka"] for p in nok])
Wh = {}
for p in nok:
    Wh[p["tabaka"]] = p["tabaka_piksel"]
top = sum(Wh.values())
Wh = {h: v / top for h, v in Wh.items()}
haritalar = {BIZ: np.array([p["harita"] for p in nok]), "worldcover": np.array([p["worldcover"] for p in nok])}


def referans(esnek):
    """Her nokta için doğru sayılan sınıflar kümesi (None = dışarıda)."""
    ref = []
    for p in nok:
        d = k[p["id"]]
        if d["karar"] == "sinif":
            ref.append({d["sinif"]})
        elif esnek and d["karar"] == "not" and ADAY.get(p["id"]):
            ref.append(ADAY[p["id"]])
        else:
            ref.append(None)
    return ref


def tahmin(ref, m, idx):
    """idx: kullanılacak nokta indisleri (bootstrap için). Döner: OA, UA[8], PA[8], alan[8] (oran)."""
    t, mh = tab[idx], m[idx]
    r = [ref[i] for i in idx]
    gecerli = np.array([x is not None for x in r])
    dogru = np.array([x is not None and mh[j] in x for j, x in enumerate(r)])
    # Referans tek sınıfa indirgenir (alan ve PA için): haritayla uyuşan aday, yoksa kümedeki ilk sınıf.
    tek = np.array([-1 if x is None else (mh[j] if mh[j] in x else min(x)) for j, x in enumerate(r)])

    def ort(ol):
        s = 0.0
        for h, w in Wh.items():
            sec = (t == h) & gecerli
            if sec.sum():
                s += w * ol[sec].mean()
        return s

    oa = ort(dogru.astype(float))
    ua, pa, alan = [], [], []
    for c in range(8):
        hm = ort((mh == c).astype(float))
        hr = ort((tek == c).astype(float))
        ik = ort(((mh == c) & dogru).astype(float))
        ua.append(ik / hm if hm > 0 else np.nan)
        pa.append(ik / hr if hr > 0 else np.nan)
        alan.append(hr)
    return oa, np.array(ua), np.array(pa), np.array(alan)


def bootstrap(ref, m, tekrar=2000, tohum=7):
    rng = np.random.default_rng(tohum)
    gruplar = [np.flatnonzero(tab == h) for h in Wh]
    sonuc = []
    for _ in range(tekrar):
        idx = np.concatenate([rng.choice(g, g.size, replace=True) for g in gruplar])
        oa, ua, pa, al = tahmin(ref, m, idx)
        sonuc.append(np.concatenate([[oa], ua, pa, al]))
    s = np.array(sonuc)
    return np.nanpercentile(s, 2.5, axis=0), np.nanpercentile(s, 97.5, axis=0)


if __name__ == "__main__":
    toplam_ha = top * 0.01  # 10 m piksel = 0.01 ha
    cikti = {"onayli_adaylar": ONAYLI, "toplam_ha": round(toplam_ha), "okumalar": {}}
    hepsi = np.arange(len(nok))
    for okuma in ("KESIN", "ESNEK"):
        ref = referans(okuma == "ESNEK")
        kul = sum(x is not None for x in ref)
        cikti["okumalar"][okuma] = {"kullanilan_nokta": kul, "haritalar": {}}
        print(f"\n===== {okuma}: {kul} nokta kullanıldı" + ("" if okuma == "KESIN" or ONAYLI else " (aday kümeleri ONAY BEKLİYOR)"))
        for ad, m in haritalar.items():
            oa, ua, pa, al = tahmin(ref, m, hepsi)
            lo, hi = bootstrap(ref, m)
            g = lambda v, i: [round(float(v), 3), round(float(lo[i]), 3), round(float(hi[i]), 3)]
            d = {"genel": g(oa, 0), "sinif": {}}
            print(f"-- {ad}: genel doğruluk {oa:.3f}  [{lo[0]:.3f} - {hi[0]:.3f}]")
            for c in range(8):
                d["sinif"][S[c]] = {"UA": g(ua[c], 1 + c), "PA": g(pa[c], 9 + c),
                                    "alan_ha": [round(float(x) * toplam_ha) for x in (al[c], lo[17 + c], hi[17 + c])]}
                print(f"   {S[c]:12s} UA {ua[c]:.2f} [{lo[1+c]:.2f}-{hi[1+c]:.2f}]  PA {pa[c]:.2f} [{lo[9+c]:.2f}-{hi[9+c]:.2f}]"
                      f"  alan {al[c]*toplam_ha:6.0f} ha [{lo[17+c]*toplam_ha:.0f}-{hi[17+c]*toplam_ha:.0f}]")
            cikti["okumalar"][okuma]["haritalar"][ad] = d
        # İki harita aynı noktalarda: fark ve aralığı (eşli bootstrap)
        rng = np.random.default_rng(11)
        gruplar = [np.flatnonzero(tab == h) for h in Wh]
        farklar = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(gg, gg.size, replace=True) for gg in gruplar])
            farklar.append(tahmin(ref, haritalar[BIZ], idx)[0] - tahmin(ref, haritalar["worldcover"], idx)[0])
        f0 = tahmin(ref, haritalar[BIZ], hepsi)[0] - tahmin(ref, haritalar["worldcover"], hepsi)[0]
        flo, fhi = np.percentile(farklar, [2.5, 97.5])
        cikti["okumalar"][okuma][f"fark_{BIZ}_eksi_wc"] = [round(float(f0), 3), round(float(flo), 3), round(float(fhi), 3)]
        print(f"-- fark ({BIZ} - WorldCover): {f0:+.3f}  [{flo:+.3f} , {fhi:+.3f}]")

    (KOK / "modeller" / f"{AD}_dogruluk.json").write_text(json.dumps(cikti, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nyazıldı: modeller/{AD}_dogruluk.json")
