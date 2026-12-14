"""10 - 2026 serisinden (60 gün) model girdisini ve yeşillik takvimini üret.

1. Her gün için temiz piksel maskesi (SCL): 2 koyu alan, 4 bitki, 5 çıplak, 6 su, 7 sınıflanmamış.
   Bulut, gölge, sirrus, kar, veri-yok kullanılmaz.
2. NDVI serisi: her gün için (B08-B04)/(B08+B04), kirli piksel = NaN.  -> veri/hazir26/ndvi_seri.npy
3. İki aylık medyan kompozitler (6 dönem x 10 bant = 60 kanal). Medyan, kalan bulut/gölge
   kırıntılarını da bastırır. Bir dönemde hiç temiz gözlem yoksa komşu dönemlerden doğrusal doldurulur.
   -> veri/s2_2026_kompozit/D1..D6.tif (uint16) ve veri/hazir26/kompozit.npy (float32 yansıma)
"""
from pathlib import Path
import json

import numpy as np
import rasterio

KOK = Path(__file__).resolve().parents[1]
SERI = KOK / "veri" / "s2_2026"
KOMP = KOK / "veri" / "s2_2026_kompozit"; KOMP.mkdir(exist_ok=True)
HZ = KOK / "veri" / "hazir26"; HZ.mkdir(exist_ok=True)
TEMIZ = [2, 4, 5, 6, 7]
DONEMLER = [("D1", "Ara–Oca", ["2025-12", "2026-01"]), ("D2", "Şub–Mar", ["2026-02", "2026-03"]),
            ("D3", "Nis–May", ["2026-04", "2026-05"]), ("D4", "Haz–Tem", ["2026-06", "2026-07"]),
            ("D5", "Ağu–Eyl", ["2026-08", "2026-09"]), ("D6", "Eki–Kas", ["2026-10", "2026-11"])]

ozet = json.loads((SERI / "ozet.json").read_text(encoding="utf-8"))
tarihler = sorted(t for t, k in ozet.items() if k["kullanildi"])
with rasterio.open(SERI / f"{tarihler[0]}.tif") as s:
    prof = s.profile
    H, W = s.height, s.width
print(f"{len(tarihler)} gün, {H}x{W}")

maske = {}
for t in tarihler:
    with rasterio.open(SERI / f"{t}_scl.tif") as s:
        maske[t] = np.isin(s.read(1), TEMIZ)

# --- NDVI serisi ---
ndvi = np.full((len(tarihler), H, W), np.nan, np.float16)
for i, t in enumerate(tarihler):
    with rasterio.open(SERI / f"{t}.tif") as s:
        r, n = s.read(3).astype(np.float32), s.read(7).astype(np.float32)
    v = (n - r) / (n + r + 1e-6)
    ndvi[i] = np.where(maske[t] & (n + r > 0), v, np.nan)
np.save(HZ / "ndvi_seri.npy", ndvi)
(HZ / "seri_tarihler.json").write_text(json.dumps(tarihler), encoding="utf-8")
gozlem = np.isfinite(ndvi).sum(0)
print(f"piksel başı temiz gözlem: min {gozlem.min()}, medyan {np.median(gozlem):.0f}, max {gozlem.max()}")

# --- iki aylık kompozitler ---
komp = np.full((len(DONEMLER), 10, H, W), np.nan, np.float32)
for di, (kod, ad, aylar) in enumerate(DONEMLER):
    gunler = [t for t in tarihler if t[:7] in aylar]
    for b in range(10):
        y = np.full((len(gunler), H, W), np.nan, np.float32)
        for j, t in enumerate(gunler):
            with rasterio.open(SERI / f"{t}.tif") as s:
                a = s.read(b + 1).astype(np.float32)
            y[j] = np.where(maske[t] & (a > 0), a, np.nan)
        with np.errstate(all="ignore"):
            komp[di, b] = np.nanmedian(y, axis=0)
    eksik = np.isnan(komp[di, 0]).mean()
    print(f"{kod} {ad}: {len(gunler)} gün, temiz gözlemi olmayan piksel %{100 * eksik:.2f}")

# boşlukları komşu dönemlerden doğrusal doldur (dönem ekseni boyunca)
idx = np.arange(len(DONEMLER))
bos = np.isnan(komp)
if bos.any():
    for b in range(10):
        k = komp[:, b].reshape(len(DONEMLER), -1)
        sorunlu = np.flatnonzero(np.isnan(k).any(0))
        for p in sorunlu:
            s = k[:, p]; ok = ~np.isnan(s)
            if ok.any():
                k[:, p] = np.interp(idx, idx[ok], s[ok])
            else:
                k[:, p] = 0
        komp[:, b] = k.reshape(len(DONEMLER), H, W)
print(f"doldurulan değer oranı: %{100 * bos.mean():.3f}")

for di, (kod, ad, _) in enumerate(DONEMLER):
    with rasterio.open(KOMP / f"{kod}.tif", "w", **{**prof, "count": 10, "dtype": "uint16"}) as d:
        d.write(np.clip(komp[di], 0, 65535).astype(np.uint16))
        d.update_tags(donem=ad)
np.save(HZ / "kompozit.npy", komp / 10000.0)
(HZ / "donemler.json").write_text(json.dumps([[k, a] for k, a, _ in DONEMLER], ensure_ascii=False), encoding="utf-8")
print("Bitti.")
