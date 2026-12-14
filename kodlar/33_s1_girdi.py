"""33 - Radarlı girdi: 84 kanala her iki aylık dönem için radar eklenir (84 + 18 = 102 kanal).

Her dönem (Ara–Oca, Şub–Mar, Nis–May, Haz–Tem, Ağu–Eyl, Eki–Kas) için o dönemdeki bütün geçişlerin
piksel bazında MEDYANI (dB): VV, VH ve VH - VV (dB farkı = oran). Medyan radar beneğini (speckle) bastırır.
Standartlaştırma 13/25 ile aynı yöntem (eğitim bloklarından 400 bin örnek, tohum 0).

Çıktı: veri/hazir26/girdi_radar.npy (float16, 102 x H x W), istatistik_radar.json, veri/s1_2026/kompozit_s1.npy
"""
from pathlib import Path
import json

import numpy as np
import rasterio

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
S1 = KOK / "veri" / "s1_2026"
YOK = -32768
AYLAR = [(12, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]

dosyalar = sorted(p for p in S1.glob("????-??-??.tif"))
donem = {d: [] for d in range(6)}
for p in dosyalar:
    ay = int(p.stem[5:7])
    donem[next(d for d, a in enumerate(AYLAR) if ay in a)].append(p)
print("dönem başı geçiş:", {d: len(v) for d, v in donem.items()})

x0 = np.load(HZ / "girdi.npy", mmap_mode="r")
y = np.load(HZ / "etiket.npy"); bolme = np.load(HZ / "bolme.npy")
C0, H, W = x0.shape
ornek = np.random.default_rng(0).choice(np.flatnonzero((bolme == 0) & (y < 255)), 400_000, replace=False)

komp = np.empty((6, 3, H, W), np.float32)
for d, ps in donem.items():
    yigin = np.empty((len(ps), 2, H, W), np.float32)
    for j, p in enumerate(ps):
        with rasterio.open(p) as s:
            a = s.read().astype(np.float32)
        a[a == YOK] = np.nan
        yigin[j] = a / 100
    med = np.nanmedian(yigin, axis=0)
    del yigin
    komp[d, 0], komp[d, 1] = med[0], med[1]
    komp[d, 2] = med[1] - med[0]
    print(f"dönem {d}: VV medyan {np.nanmedian(med[0]):.1f} dB, VH {np.nanmedian(med[1]):.1f} dB, boş {np.isnan(med).mean():.4f}")
np.save(S1 / "kompozit_s1.npy", komp.astype(np.float16))

x = np.empty((C0 + 18, H, W), np.float16)
x[:C0] = x0
ist = {"ad": [], "ortalama": [], "sapma": []}
c = C0
for b, ad in enumerate(("VV", "VH", "VHeksiVV")):
    for d in range(6):
        a = komp[d, b]
        v = a.ravel()[ornek]
        m, s = float(np.nanmean(v)), float(np.nanstd(v) + 1e-6)
        x[c] = np.nan_to_num((a - m) / s).astype(np.float16)
        ist["ad"].append(f"{ad}_d{d}"); ist["ortalama"].append(round(m, 4)); ist["sapma"].append(round(s, 4))
        c += 1
np.save(HZ / "girdi_radar.npy", x)
(HZ / "istatistik_radar.json").write_text(json.dumps(ist, ensure_ascii=False, indent=1), encoding="utf-8")
print("girdi_radar:", x.shape)
