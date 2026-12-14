"""28 - Hakem noktaları: son haritanın (tur 3) ve WorldCover'ın gerçek doğruluğunu ölçmek için örnek.

Tasarım (Olofsson vd. 2014 iyi uygulama önerileri):
- Örnek birimi: tek 10 m piksel. Kullanıcı o 10 m karenin çoğunu neyin kapladığını işaretler.
- Tabakalı rastgele örnekleme: tabakalar son haritanın 8 sınıfı. Nadir sınıflar da ölçülebilsin diye
  küçük sınıflara orantıdan fazla nokta verilir. Doğruluk hesaplanırken her nokta tabaka alanıyla tartılır,
  böylece tahmin yansız olur. Aynı noktalarla WorldCover da yansız ölçülür, çünkü her pikselin seçilme
  olasılığı biliniyor.
- Bütün alandan seçilir. Hiçbir nokta eğitime GİRMEZ ve hiçbir eğitim betiği veri/hakem/ klasörünü okumaz.
- KÖR: masaya model sınıfı, WorldCover, eğri önerisi ve tabaka gitmez. Sıra karıştırılır, sınıflar
  gruplanmaz. Tabaka ve piksel konumu yalnızca veri/hakem/noktalar.json'da tutulur (sunulan klasörün dışında).

Çıktı: veri/hakem/noktalar.json (gizli), hakem/kartlar.json (kör), hakem/kart/<id>.png, <id>_genis.png
"""
from pathlib import Path
import json, os, shutil

import cv2
import numpy as np
import rasterio
from pyproj import Transformer

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
# İkinci ve sonraki örnekler için ortam değişkenleri (varsayılanlar ilk örneğin ayarları):
#   HAKEM_AD (klasör adı: veri/<ad>/ gizli, <ad>/ masa), HARITA, TOHUM, ONEK (nokta kimliği harfi),
#   ESKI_ORNEK (önceki gizli noktalar.json yolları, ';' ile): o piksellerden nokta çekilmez.
AD = os.environ.get("HAKEM_AD", "hakem")
GIZLI = KOK / "veri" / AD
MASA = KOK / AD
for d in (GIZLI, MASA / "kart"):
    d.mkdir(parents=True, exist_ok=True)
if (GIZLI / "noktalar.json").exists():
    raise SystemExit(f"veri/{AD}/noktalar.json zaten var: örnek bir kez çekilir, üzerine yazılmaz.")

HARITA = os.environ.get("HARITA", "t26_tur3")
PAY = {"Tarım": 150, "Çayır/otlak": 80, "Yapılaşmış": 60, "Ağaç": 40, "Çalılık": 40, "Çıplak": 40, "Sulak alan": 40, "Su": 30}
TOHUM = int(os.environ.get("TOHUM", "20261208"))
ONEK = os.environ.get("ONEK", "h")
ESKI = [p for p in os.environ.get("ESKI_ORNEK", "").split(";") if p]
YAKIN, PANEL, GENIS, ARA = 50, 200, 300, 4

kd = json.loads((KOK / "masa_2026_tur0" / "kartlar.json").read_text(encoding="utf-8"))
SINIF = kd["sinif"]
harita = np.load(HZ / f"{HARITA}_tahmin.npy")
wc = np.load(KOK / "veri" / "hazir" / "etiket.npy")
H, W = harita.shape
with rasterio.open(KOK / "veri" / "etiket" / "worldcover_2021.tif") as s:
    tr, crs = s.transform, s.crs
donus = Transformer.from_crs(crs, 4326, always_xy=True)

dislanan = np.zeros(H * W, bool)
for yol in ESKI:
    for p in json.loads(Path(yol).read_text(encoding="utf-8"))["noktalar"]:
        dislanan[p["r"] * W + p["c"]] = True
rng = np.random.default_rng(TOHUM)
noktalar = []
for s, ad in enumerate(SINIF):
    tum = np.flatnonzero(harita.ravel() == s)
    havuz = tum[~dislanan[tum]]
    sec = rng.choice(havuz, size=PAY[ad], replace=False)
    for p in sec:
        r, c = divmod(int(p), W)
        x, y = tr * (c + 0.5, r + 0.5)
        lon, lat = donus.transform(x, y)
        noktalar.append({"r": r, "c": c, "x": round(x, 1), "y": round(y, 1), "enlem": round(lat, 6), "boylam": round(lon, 6),
                         "tabaka": s, "tabaka_piksel": int(tum.size), "harita": s, "worldcover": int(wc[r, c])})
rng.shuffle(noktalar)
for j, n in enumerate(noktalar):
    n["id"] = f"{ONEK}{j + 1:03d}"

# --- görüntüler (18/23 ile aynı germe) ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
n24 = np.load(HZ / "ndvi_24.npy", mmap_mode="r")
GERCEK, YR, KENT = (0, 1, 2), (1, 2, 6), (2, 8, 9)
germe = {bt: [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in bt] for d in range(6)] for bt in (GERCEK, YR, KENT)}


def kesit(d, bantlar, r0, c0, boyut):
    return np.dstack([(np.clip((np.asarray(komp[d, b, r0:r0 + boyut, c0:c0 + boyut], np.float32) - lo) / (hi - lo), 0, 1)
                       * 255).astype(np.uint8) for b, (lo, hi) in zip(bantlar, germe[bantlar][d])])


def pencere(r, c, boyut):
    return int(np.clip(r - boyut // 2, 0, H - boyut)), int(np.clip(c - boyut // 2, 0, W - boyut))


def arti(p, cy, cx, bosluk, kol, kal=1):
    """Ortası boş artı işareti: noktanın kendisini örtmez."""
    for (a, b), (e, f) in (((cx - bosluk - kol, cy), (cx - bosluk, cy)), ((cx + bosluk, cy), (cx + bosluk + kol, cy)),
                           ((cx, cy - bosluk - kol), (cx, cy - bosluk)), ((cx, cy + bosluk), (cx, cy + bosluk + kol))):
        cv2.line(p, (a, b), (e, f), (0, 0, 0), kal + 2); cv2.line(p, (a, b), (e, f), (0, 240, 255), kal)


kartlar = []
o = PANEL / YAKIN
for n in noktalar:
    r, c = n["r"], n["c"]
    r0, c0 = pencere(r, c, YAKIN)
    cy, cx = int((r - r0 + 0.5) * o), int((c - c0 + 0.5) * o)
    paneller = [kesit(d, GERCEK, r0, c0, YAKIN) for d in range(6)] + [kesit(2, YR, r0, c0, YAKIN), kesit(4, YR, r0, c0, YAKIN),
                                                                    kesit(3, KENT, r0, c0, YAKIN)]
    tuval = np.full((PANEL * 2 + 6, PANEL * 6 + ARA * 5, 3), 30, np.uint8)
    for j, p in enumerate(paneller):
        p = cv2.resize(np.ascontiguousarray(p), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(p, (cx - int(o / 2) - 2, cy - int(o / 2) - 2), (cx + int(o / 2) + 1, cy + int(o / 2) + 1), (0, 240, 255), 1)
        arti(p, cy, cx, 9, 14)
        rr, cc = divmod(j, 6)
        tuval[rr * (PANEL + 6):rr * (PANEL + 6) + PANEL, cc * (PANEL + ARA):cc * (PANEL + ARA) + PANEL] = p
    cv2.imwrite(str(MASA / "kart" / f"{n['id']}.png"), tuval)

    g0, h0 = pencere(r, c, GENIS)
    gy, gx = r - g0, c - h0
    gp = [kesit(1, GERCEK, g0, h0, GENIS), kesit(3, GERCEK, g0, h0, GENIS), kesit(3, KENT, g0, h0, GENIS)]
    gtuval = np.full((GENIS, GENIS * 3 + ARA * 2, 3), 30, np.uint8)
    for j, p in enumerate(gp):
        p = np.ascontiguousarray(p)
        cv2.rectangle(p, (c0 - h0, r0 - g0), (c0 - h0 + YAKIN, r0 - g0 + YAKIN), (255, 255, 255), 1)
        arti(p, gy, gx, 5, 12)
        gtuval[:, j * (GENIS + ARA):j * (GENIS + ARA) + GENIS] = p
    cv2.imwrite(str(MASA / "kart" / f"{n['id']}_genis.png"), gtuval)

    kartlar.append({"id": n["id"], "enlem": n["enlem"], "boylam": n["boylam"], "olcek_m": YAKIN * 10, "genis_m": GENIS * 10,
                    "egri": [round(float(v), 3) for v in np.asarray(n24[:, r, c], np.float32)]})

(GIZLI / "noktalar.json").write_text(json.dumps({"harita": HARITA, "tohum": TOHUM, "pay": PAY, "sinif": SINIF,
                                                 "toplam_piksel": int(H * W), "noktalar": noktalar}, ensure_ascii=False, indent=1), encoding="utf-8")
(MASA / "kartlar.json").write_text(json.dumps({"sinif": SINIF, "renk": kd["renk"], "donemler": kd["donemler"], "kartlar": kartlar},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
for f in ("rehber.html", "rehber_veri.json"):
    shutil.copy(KOK / "masa" / f, MASA / f)
if not (MASA / "hakem.html").exists():
    shutil.copy(KOK / "hakem" / "hakem.html", MASA / "hakem.html")
if (KOK / "masa" / "rehber").exists() and not (MASA / "rehber").exists():
    shutil.copytree(KOK / "masa" / "rehber", MASA / "rehber")
print(f"{len(noktalar)} nokta | tabaka payları: {PAY}")
