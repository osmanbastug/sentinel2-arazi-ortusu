"""13 - 2026 model girdisi ve arındırılmış WorldCover etiketi.

Girdi (84 kanal): 6 iki aylık kompozit x 10 bant (60) + 24 yarım aylık NDVI. Eğitim bloklarından
standartlaştırılır. Blok bölmesi 2021 aşamasıyla aynı (veri/hazir/bolme.npy).

Etiket arındırma (muhafazakâr): WorldCover 2021 sınıfı, 2026 eğrisine göre makine eşleştirmesinde
güçlü biçimde çelişiyorsa (T=8 yumuşatmayla olasılık < %1) piksel eğitimde kullanılmaz (255).
İlk denemede T=1 ve %5 eşiğiyle WorldCover'ın %28'i atılıyordu: en yakın referans eşleştirmesi tipik
örneklerde %91 isabetli ama sınır/karışık/tipik olmayan piksellerde aşırı kesin. Bu yüzden gevşetildi.

Ayrıca her piksel için 9 referansa uzaklık (ref_d2.npy) kaydedilir; masa kartlarında
"eğriye en yakın 1. ve 2. referans" sıralaması buradan gelir.
"""
from pathlib import Path
import json, shutil

import numpy as np

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
T_ARINDIR, ESIK = 8.0, 0.01

ref = json.loads((HZ / "referans.json").read_text(encoding="utf-8"))
RS = np.array(ref["sinif"])
mu, sap, w = (np.array(ref[k], np.float32) for k in ("mu", "sap", "w"))
y = np.load(KOK / "veri" / "hazir" / "etiket.npy")
bolme = np.load(KOK / "veri" / "hazir" / "bolme.npy")
shutil.copy(KOK / "veri" / "hazir" / "bolme.npy", HZ / "bolme.npy")
oz = np.load(HZ / "ozellik.npy", mmap_mode="r")
F, H, W = oz.shape
ozf = oz.reshape(F, -1)

ref_d2 = np.empty((len(RS), H * W), np.float16)
for a in range(0, H * W, 400_000):
    X = np.asarray(ozf[:, a:a + 400_000], np.float32)
    z = (X[None] - mu[:, :, None]) / sap[None, :, None]
    ref_d2[:, a:a + 400_000] = np.minimum((w[None, :, None] * z ** 2).sum(1), 6e4)
np.save(HZ / "ref_d2.npy", ref_d2.reshape(len(RS), H, W))

ds = np.stack([ref_d2[RS == s].astype(np.float32).min(0) for s in range(8)])  # 8 x N
p = np.exp(-(ds - ds.min(0)) / T_ARINDIR); p /= p.sum(0)
yf = y.ravel()
gecerli = yf < 255
wc_p = np.where(gecerli, p[np.where(gecerli, yf, 0), np.arange(yf.size)], 1)
celiski = gecerli & (wc_p < ESIK)
y2 = np.where(celiski, 255, yf).reshape(y.shape).astype(np.uint8)
np.save(HZ / "etiket.npy", y2)
del ds, p

SINIF = ["Ağaç", "Çalılık", "Çayır/otlak", "Tarım", "Yapılaşmış", "Çıplak", "Su", "Sulak alan"]
oran = round(100 * celiski.sum() / gecerli.sum(), 2)
cikan = {SINIF[k]: round(100 * (celiski & (yf == k)).sum() / max(1, (yf == k).sum()), 1) for k in range(8)}
print(f"WorldCover piksellerinin %{oran}'i 2026 eğrisiyle güçlü çelişiyor -> eğitimden çıkarıldı")
print("sınıf bazında (%):", cikan)

# --- girdi ---
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
n24 = np.load(HZ / "ndvi_24.npy", mmap_mode="r")
C = 60 + 24
x = np.empty((C, H, W), np.float16)
egt = (bolme == 0) & (y2 < 255)
ornek = np.random.default_rng(0).choice(np.flatnonzero(egt), 400_000, replace=False)
ort, sp = [], []
for c in range(C):
    a = np.asarray(komp[c // 10, c % 10], np.float32) if c < 60 else np.asarray(n24[c - 60], np.float32)
    v = a.ravel()[ornek]
    m, s = float(v.mean()), float(v.std() + 1e-6)
    x[c] = ((a - m) / s).astype(np.float16)
    ort.append(m); sp.append(s)
np.save(HZ / "girdi.npy", x)

ist = json.loads((KOK / "veri" / "hazir" / "istatistik.json").read_text(encoding="utf-8"))
for k in ("tarihler", "bantlar", "sinif_dagilimi_%"):
    ist.pop(k, None)
ist.update({"girdi": "6 iki aylık kompozit x 10 bant + 24 yarım aylık NDVI", "kanal": C,
            "ortalama": [round(v, 5) for v in ort], "sapma": [round(v, 5) for v in sp],
            "etiket_arindirma": {"T": T_ARINDIR, "esik": ESIK, "cikarilan_%": oran, "sinif_bazinda_%": cikan}})
(HZ / "istatistik.json").write_text(json.dumps(ist, ensure_ascii=False, indent=1), encoding="utf-8")
print("Girdi:", x.shape)
