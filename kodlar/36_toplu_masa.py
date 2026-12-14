"""36 - Toplu hakem masası: yayında herkesin deneyebileceği kör masa için statik veri.

Kaynak: ikinci hakem örneği (480 nokta, son harita tur 4). Sayfa sunucusuz çalışır (GitHub Pages ya da çift tık),
bu yüzden veri .json değil .js dosyalarına yazılır.

- 480 nokta, tabaka payları korunarak 10 ayrık tura (48'er nokta) bölünür. Aynı turu yapan iki kişi doğrudan
  kıyaslanabilir; 10 tur birlikte örneğin tamamıdır.
- veri.js KÖRDÜR: tabaka, harita, WorldCover ve ilk hakemin kararı yoktur.
- cevaplar.js yalnızca tur bitince yüklenir. İlk hakemin NOTLARI BİLEREK YAZILMAZ: yalnızca sınıf kararı.

Çıktı: toplu_masa/veri.js, cevaplar.js, rehber.js, g/<id>.webp (9 yakın kare, 50x50), g/<id>_g.webp (3 uzak kare), r/*.webp
Elle yazılan sayfalar (bu betik dokunmaz): toplu_masa/index.html, rehber.html, stil.css
"""
from pathlib import Path
import json

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
CIK = KOK / "toplu_masa"
for d in ("g", "r"):
    (CIK / d).mkdir(parents=True, exist_ok=True)
oku = lambda p: json.loads(p.read_text(encoding="utf-8"))
js = lambda p, ad, v: p.write_text(f"window.{ad} = {json.dumps(v, ensure_ascii=False, separators=(',', ':'))};\n", encoding="utf-8")

gizli, kart = oku(KOK / "veri" / "hakem2" / "noktalar.json"), oku(KOK / "hakem2" / "kartlar.json")
karar, olcum = oku(KOK / "hakem2" / "kararlar.json"), oku(KOK / "modeller" / "hakem2_dogruluk.json")
nok = gizli["noktalar"]
SINIF = gizli["sinif"]
egri = {k["id"]: k["egri"] for k in kart["kartlar"]}

# --- 10 tur: her tabaka 10'a eşit bölünür ---
TUR = 10
rng = np.random.default_rng(20261211)
tur = {}
for s in range(len(SINIF)):
    ids = [p["id"] for p in nok if p["tabaka"] == s]
    assert len(ids) % TUR == 0
    for j, i in enumerate(rng.permutation(len(ids))):
        tur[ids[i]] = j % TUR

# --- görseller (28 ile aynı germe, aynı bant üçlüleri; işaretleri sayfa çizer) ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
H, W = komp.shape[2:]
YAKIN, GENIS = 50, 300
GERCEK, YR, KENT = (0, 1, 2), (1, 2, 6), (2, 8, 9)
germe = {bt: [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in bt] for d in range(6)] for bt in (GERCEK, YR, KENT)}


def kesit(d, bantlar, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, germe[bantlar][d])])


def pencere(r, c, boyut):
    return int(np.clip(r - boyut // 2, 0, H - boyut)), int(np.clip(c - boyut // 2, 0, W - boyut))


kartlar = []
for p in nok:
    r, c = p["r"], p["c"]
    r0, c0 = pencere(r, c, YAKIN)
    g0, h0 = pencere(r, c, GENIS)
    yakin = np.hstack([kesit(d, GERCEK, r0, c0, YAKIN) for d in range(6)]
                      + [kesit(2, YR, r0, c0, YAKIN), kesit(4, YR, r0, c0, YAKIN), kesit(3, KENT, r0, c0, YAKIN)])
    genis = np.hstack([kesit(1, GERCEK, g0, h0, GENIS), kesit(3, GERCEK, g0, h0, GENIS), kesit(3, KENT, g0, h0, GENIS)])
    cv2.imwrite(str(CIK / "g" / f"{p['id']}.webp"), yakin, [cv2.IMWRITE_WEBP_QUALITY, 101])  # 101 = kayıpsız
    cv2.imwrite(str(CIK / "g" / f"{p['id']}_g.webp"), genis, [cv2.IMWRITE_WEBP_QUALITY, 88])
    # y: yakın karede satır/sütun; u: uzak karede satır/sütun; k: yakın karenin uzak karedeki sol üst köşesi
    kartlar.append({"id": p["id"], "t": tur[p["id"]], "e": p["enlem"], "b": p["boylam"],
                    "y": [r - r0, c - c0], "u": [r - g0, c - h0], "k": [r0 - g0, c0 - h0], "n": egri[p["id"]]})
js(CIK / "veri.js", "VERI", {"masa": "seyrek-2026-hakem2", "sinif": SINIF, "renk": kart["renk"], "donemler": kart["donemler"],
                             "tur_sayisi": TUR, "kartlar": kartlar})

# --- cevaplar ---
agirlik = [0.0] * len(SINIF)
for p in nok:
    agirlik[p["tabaka"]] = p["tabaka_piksel"] / gizli["toplam_piksel"]
assert abs(sum(agirlik) - 1) < 1e-9
ref = {p["id"]: karar[p["id"]]["sinif"] if karar[p["id"]]["karar"] == "sinif" else None for p in nok}


def agirlikli(noktalar, alan):
    """29'daki tahminci; boş kalan tabaka varsa ağırlıklar yeniden ölçeklenir (sayfadaki hesapla aynı)."""
    pay = payda = 0.0
    for s, w in enumerate(agirlik):
        g = [ref[p["id"]] == p[alan] for p in noktalar if p["tabaka"] == s and ref[p["id"]] is not None]
        if g:
            pay += w * float(np.mean(g)); payda += w
    return pay / payda


tum = agirlikli(nok, "harita")
resmi = {h: olcum["okumalar"]["KESIN"]["haritalar"][h]["genel"] for h in ("tur4", "worldcover")}
assert abs(tum - resmi["tur4"][0]) < 1e-3 and abs(agirlikli(nok, "worldcover") - resmi["worldcover"][0]) < 1e-3
turlar = [agirlikli([p for p in nok if tur[p["id"]] == t], "harita") for t in range(TUR)]
js(CIK / "cevaplar.js", "CEVAP", {"agirlik": [round(w, 6) for w in agirlik], "resmi": resmi,
                                  "tur_araligi": [round(min(turlar), 3), round(max(turlar), 3)],
                                  "nokta": {p["id"]: [p["harita"], p["worldcover"], ref[p["id"]]] for p in nok}})

# --- rehber: iç notlar ayıklanmış genel sürüm ---
rv = oku(KOK / "hakem2" / "rehber_veri.json")
KURAL = [
    "<b>Karenin kendisine bak.</b> Soru çevrenin ne olduğu değil, 10 m × 10 m'lik sarı karenin ne ile örtülü olduğu. Karışıksa yarısından çoğunu kaplayan sınıfı seç.",
    "<b>Örtü, kullanım değil.</b> Ağaçlı mezarlık ağaçtır. Yol, otopark ve beton yapılaşmıştır.",
    "<b>Zeytinlik ve meyve bahçesi ağaçtır.</b> Tarım yalnızca her yıl ekilip hasat edilen tarladır. WorldCover da böyle tanımlar.",
    rv["kurallar"][0],
    rv["kurallar"][1], rv["kurallar"][3],
    "<b>Örnek eğriler birebir tutmak zorunda değil.</b> Önemli olan şekil: ne zaman yükseliyor, ne zaman ve nasıl düşüyor.",
    "<b>Gerçekten seçemiyorsan “Emin değilim” de.</b> Tahmin yürütmekten iyidir.",
]
siniflar = []
for s in rv["siniflar"]:
    ornek = []
    for o in s["ornekler"]:
        ad = Path(o["resim"]).stem
        cv2.imwrite(str(CIK / "r" / f"{ad}.webp"), cv2.imread(str(KOK / "hakem2" / o["resim"])), [cv2.IMWRITE_WEBP_QUALITY, 101])
        ornek.append({"resim": f"r/{ad}.webp", "egri": [round(v, 3) for v in o["egri"]]})
    tanim = s["tanim"].replace("ZEYTİNLİK", "zeytinlik").replace(
        " Kural (8 Aralık 2026 kararı): çok yıllık odunsu ürünler tarım değil ağaç sayılır (WorldCover ile aynı tanım).",
        " Çok yıllık odunsu ürünler tarım değil ağaç sayılır.")
    assert "kararı" not in tanim
    siniflar.append({**{k: s[k] for k in ("ad", "renk", "grafik", "goruntu", "medyan", "q25", "q75")}, "tanim": tanim, "ornekler": ornek,
                     "karisan": s["en_cok_karistigi"]})
js(CIK / "rehber.js", "REHBER", {"donemler": rv["donemler"], "kurallar": KURAL, "siniflar": siniflar})

boyut = sum(f.stat().st_size for f in CIK.rglob("*") if f.is_file()) / 1e6
print(f"{len(kartlar)} nokta, {TUR} tur x {len(nok) // TUR} | klasör {boyut:.1f} MB")
print(f"ilk hakemin turlarında tur 4 doğruluğu: {[round(t, 3) for t in turlar]} | tamamı {tum:.3f}")
