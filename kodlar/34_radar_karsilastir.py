"""34 - Radar deneyi karşılaştırması: tur 4 (radarsız) ve tur 4r (radarlı), 3'er tohum + topluluk.

Ölçüt: ESKİ 480 hakem noktası (29_hakem_dogruluk.py tahmincisi, KESİN okuma, alan ağırlıklı).
Bu noktalar hiçbir eğitime girmedi. Burada "doğrulama seti" olarak kullanılıyor: hangi sürümün seçileceğine
bunlarla karar verilir. Seçim yapıldığı için bu noktalardaki rakam hafif iyimser olur; son harita
YENİ bir hakem örneğiyle ölçülecek.
Karar kuralı: radarlı topluluğun farkı, eşli bootstrap %95 aralığında sıfırın üstündeyse VE tohumlar arası
oynamadan büyükse radar eklenir.

Çıktı: modeller/radar_deneyi.json
"""
from pathlib import Path
import importlib.util, json

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
sp = importlib.util.spec_from_file_location("hd", KOK / "kodlar" / "29_hakem_dogruluk.py")
hd = importlib.util.module_from_spec(sp); sp.loader.exec_module(hd)
S, nok = hd.S, hd.nok
r = np.array([p["r"] for p in nok]); c = np.array([p["c"] for p in nok])
ref = hd.referans(False)
hepsi = np.arange(len(nok))


def ozet(m):
    oa, ua, pa, _ = hd.tahmin(ref, m, hepsi)
    return {"genel": round(float(oa), 3),
            **{f"{S[k]}_UA": round(float(ua[k]), 2) for k in (0, 1, 2, 4, 5)},
            **{f"{S[k]}_PA": round(float(pa[k]), 2) for k in (0, 1, 2, 4, 5)}}


sonuc, haritalar = {}, {}
for tur in ("tur4", "tur4r"):
    ol = 0
    for t in range(3):
        o = np.load(HZ / f"t26_{tur}_s{t}_olasilik.npy", mmap_mode="r")
        ol = ol + np.asarray(o[:, r, c], np.float32)
        m = np.load(HZ / f"t26_{tur}_s{t}_tahmin.npy")[r, c]
        sonuc[f"{tur}_s{t}"] = ozet(m)
    haritalar[tur] = ol.argmax(0)
    sonuc[f"{tur}_topluluk"] = ozet(haritalar[tur])
sonuc["worldcover"] = ozet(hd.haritalar["worldcover"])

rng = np.random.default_rng(11)
gruplar = [np.flatnonzero(hd.tab == h) for h in hd.Wh]
fark = []
for _ in range(2000):
    idx = np.concatenate([rng.choice(g, g.size, replace=True) for g in gruplar])
    fark.append(hd.tahmin(ref, haritalar["tur4r"], idx)[0] - hd.tahmin(ref, haritalar["tur4"], idx)[0])
f0 = hd.tahmin(ref, haritalar["tur4r"], hepsi)[0] - hd.tahmin(ref, haritalar["tur4"], hepsi)[0]
lo, hi = np.percentile(fark, [2.5, 97.5])
tohum_oynama = {tur: round(max(sonuc[f"{tur}_s{t}"]["genel"] for t in range(3)) - min(sonuc[f"{tur}_s{t}"]["genel"] for t in range(3)), 3)
                for tur in ("tur4", "tur4r")}
sonuc["fark_radarli_eksi_radarsiz"] = [round(float(f0), 3), round(float(lo), 3), round(float(hi), 3)]
sonuc["tohum_oynamasi_genel"] = tohum_oynama
sonuc["noktalarda_farkli_sinif"] = int((haritalar["tur4r"] != haritalar["tur4"]).sum())
(KOK / "modeller" / "radar_deneyi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")

anah = ["genel", "Ağaç_UA", "Ağaç_PA", "Çalılık_UA", "Çalılık_PA", "Çayır/otlak_UA", "Yapılaşmış_PA", "Çıplak_UA"]
print(f"{'':16s}" + "".join(f"{a:>15s}" for a in anah))
for k, v in sonuc.items():
    if isinstance(v, dict) and "genel" in v:
        print(f"{k:16s}" + "".join(f"{v[a]:>15.3f}" for a in anah))
print("fark (radarlı - radarsız, topluluk):", sonuc["fark_radarli_eksi_radarsiz"], "| tohum oynaması:", tohum_oynama,
      "| sınıfı değişen nokta:", sonuc["noktalarda_farkli_sinif"])
