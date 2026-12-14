"""15 - 2026 inceleme masası: aday lekeler, makine eğri eşleştirmesi, kart görselleri.

Aday piksel (sadece eğitim blokları): şu üç kaynaktan en az ikisi anlaşamıyorsa ya da model emin değilse:
  WorldCover 2021 sınıfı, 2026 modeli (t26_tur0), eğri eşleştirmesinin en yakın sınıfı.
Ayrıca WorldCover'ın 2026 eğrisiyle güçlü çeliştiği (arındırmada atılan) pikseller.
İnce şeritler 3x3 açmayla elenir, 20 pikselden küçük lekeler atılır, (WC, model) çiftine göre kontenjanla ~200 kart.

Eğri eşleştirmesi leke düzeyinde yapılır: lekenin ORTALAMA özellik vektörü (yarım aylık NDVI +
su/yapı/parlaklık indisleri) 9 referansla karşılaştırılır. Karta 1. ve 2. en yakın referans yazılır;
ikisinin uzaklık farkı küçükse (< 2) "iki aday yakın, görüntüye dikkat" uyarısı çıkar.
Not: Yüzde değerleri kesin olasılık değil, iki aday arasındaki görece yakınlıktır (T=4 yumuşatma).

Çıktı: masa/kartlar.json, masa/kart/<id>.png, veri/hazir26/t26_tur0_lekeler.npy
"""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa"
(MASA / "kart").mkdir(parents=True, exist_ok=True)
AD, N_KART, EN_AZ_PX, PANEL, T_GOSTER, YAKIN = "t26_tur0", 200, 20, 200, 4.0, 2.0

SINIF = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
RENK = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]
RENK_BGR = np.array([[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in RENK] + [[60, 60, 60]], np.uint8)
ref = json.loads((HZ / "referans.json").read_text(encoding="utf-8"))
REF_AD, RS = ref["ad"], np.array(ref["sinif"])
mu, sap, w = (np.array(ref[k], np.float32) for k in ("mu", "sap", "w"))

y = np.load(KOK / "veri" / "hazir" / "etiket.npy")          # WorldCover (arındırılmamış)
y2 = np.load(HZ / "etiket.npy")                             # arındırılmış
bolme = np.load(HZ / "bolme.npy")
olas = np.load(HZ / f"{AD}_olasilik.npy").astype(np.float32)
sira_m = np.argsort(-olas, 0)[:2].astype(np.uint8)
model, model2 = sira_m[0], sira_m[1]
guven = olas.max(0); del olas
H, W = y.shape

# --- aday lekeler ---
# İlk denemede (eğri eşleştirmesi de aday kaynağıydı) 917 bin aday piksel, dev ve karışık lekeler çıktı;
# 211 kartın 141'inde iki aday yakın, eğri önerisi modelle sadece 39 kartta uyuşuyordu. Düzeltme:
# aday = model != WC, model emin değil, ya da WC eğriyle güçlü çelişiyor; ve lekeler sadece aynı
# (WC, model) çiftine sahip piksellerden kurulur (homojen leke).
gec = (y < 255) & (bolme == 0)
aday = gec & ((model != y) | (guven < 0.6) | (y2 == 255))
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
kont = {k: min(len(gruplar[k]), max(2, int(round(N_KART * a / top)))) for k, a in agr.items()}
while sum(kont.values()) < N_KART and any(kont[k] < len(gruplar[k]) for k in kont):
    for k in sorted(kont, key=lambda k: -agr[k]):
        if kont[k] < len(gruplar[k]) and sum(kont.values()) < N_KART:
            kont[k] += 1
secilen = [b for k, g in gruplar.items() for b in g[:kont[k]]]
secilen.sort(key=lambda b: (b["r0"] // 250, b["c0"] // 250, b["r0"]))
print(f"seçilen kart: {len(secilen)} | kapsadığı alan %{100 * sum(b['px'] for b in secilen) / max(1, sum(b['px'] for b in bilgi)):.0f}")

# --- görüntü hazırlığı ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
germe = [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in (0, 1, 2)] for d in range(6)]
germe_yr = [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in (1, 2, 6)] for d in range(6)]


def kesit(d, bantlar, gr, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, gr)])


kartlar = []
ozf = oz.reshape(oz.shape[0], -1)
for no, b in enumerate(secilen, 1):
    kid = f"k{no:03d}"
    boyut = int(np.clip(max(b["r1"] - b["r0"], b["c1"] - b["c0"]) * 2.2, 64, 220))
    rc, cc = (b["r0"] + b["r1"]) // 2, (b["c0"] + b["c1"]) // 2
    r0 = int(np.clip(rc - boyut // 2, 0, H - boyut)); c0 = int(np.clip(cc - boyut // 2, 0, W - boyut))
    m = (leke[r0:r0 + boyut, c0:c0 + boyut] == b["leke"]).astype(np.uint8)
    kontur, _ = cv2.findContours(cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    paneller = [kesit(d, (0, 1, 2), germe[d], r0, c0, boyut) for d in range(6)]              # gerçek renk (BGR)
    paneller += [kesit(d, (1, 2, 6), germe_yr[d], r0, c0, boyut) for d in (2, 4)]           # yanlış renk Nis–May, Ağu–Eyl
    paneller += [RENK_BGR[np.minimum(y[r0:r0 + boyut, c0:c0 + boyut], 8)], RENK_BGR[model[r0:r0 + boyut, c0:c0 + boyut]]]
    karo = []
    for p in paneller:
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        cv2.drawContours(p, kontur, -1, (0, 0, 0), 4); cv2.drawContours(p, kontur, -1, (0, 240, 255), 2)
        karo.append(p)
    # tuval: 6 sütun x 2 satır; alt satırın son 2 hücresi boş (sayfa oraya eğri grafiğini koyar)
    ARA = 4
    tuval = np.full((PANEL * 2 + 6, PANEL * 6 + ARA * 5, 3), 30, np.uint8)
    for j, k in enumerate(karo):
        r, c = divmod(j, 6)
        tuval[r * (PANEL + 6):r * (PANEL + 6) + PANEL, c * (PANEL + ARA):c * (PANEL + ARA) + PANEL] = k
    ok, buf = cv2.imencode(".png", tuval)
    (MASA / "kart" / f"{kid}.png").write_bytes(buf.tobytes())

    # Eğri eşleştirmesi BÜTÜN sınıflarla (leke ortalaması). İlk sürümde sadece model ve WorldCover
    # karşılaştırılıyordu; kullanıcı k016'da yanıltıcı "%100 Ağaç" gördü (asıl en yakın Çalılıktı) ve
    # 205 kartın 89'unda en yakın sınıf iki adayın dışındaydı. Artık en yakın iki sınıf öneriliyor,
    # yüzde yerine uyum derecesi yazılıyor.
    pix = np.flatnonzero((leke == b["leke"]).ravel())
    X = np.asarray(ozf[:, pix], np.float32).mean(1)
    d2 = (w * ((X[None] - mu) / sap) ** 2).sum(1)
    sinif_ref = [int(np.flatnonzero(RS == s)[np.argmin(d2[RS == s])]) for s in range(8)]  # tarımda kışlık/yazlık
    sinif_d = np.array([d2[r] for r in sinif_ref])
    sira = np.argsort(sinif_d)[:2]

    def uyum(d):
        return "çok iyi uyuyor" if d < 3 else "uyuyor" if d < 8 else "zayıf uyuyor" if d < 20 else "uymuyor"

    kartlar.append(dict(
        id=kid, leke=b["leke"], wc=b["wc"], model=b["model"], px=b["px"], ha=round(b["px"] / 100, 2),
        guven=round(b["guven"], 2), olcek_m=boyut * 10, egri=[round(float(v), 3) for v in X[:24]],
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
yakin = sum(k["yakin"] for k in kartlar)
m1 = sum(k["oneri"][0]["sinif"] == k["model"] for k in kartlar)
w1 = sum(k["oneri"][0]["sinif"] == k["wc"] for k in kartlar)
dis = sum(k["oneri"][0]["sinif"] not in (k["model"], k["wc"]) for k in kartlar)
print(f"{len(kartlar)} kart | 'görüntüye dikkat': {yakin} | eğrinin 1. önerisi = model: {m1}, = WorldCover: {w1}, "
      f"ikisi de değil: {dis}")
