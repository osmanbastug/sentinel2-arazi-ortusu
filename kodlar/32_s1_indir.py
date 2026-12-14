"""32 - Sentinel-1 radar serisini indir (2026 tarım yılı, Aralık 2025 – Kasım 2026).

Neden: Hakem ölçümünde ağaç (UA 0,48) ve çalılık (UA 0,28) zayıf. Radar bitki YAPISINI (gövde, dal, yükseklik)
görür; optik yalnızca rengi görür. Ayrıca bulutsuz her geçişte veri verir.

Kaynak: Microsoft Planetary Computer, "sentinel-1-rtc" (arazi düzeltmeli gamma0, CC-BY-4.0).
Erişim anonim, adresler kısa ömürlü bir SAS jetonuyla imzalanır (jeton her 30 dakikada yenilenir).
Seçim: yalnızca inen yörünge 36 (tek bakış açısı -> değerler tutarlı). ~67 sahne, sahne başı ~42 MB indirme.
Kayıt: veri/s1_2026/<tarih>.tif, 2 bant (VV, VH), int16 = 100 x dB, veri yok = -32768.
Kaldığı yerden devam eder.
"""
from pathlib import Path
import os, sys, time, json

os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif,.tiff"
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from pystac_client import Client
import s2_ortak as o

CIKTI = o.KOK / "veri" / "s1_2026"
CIKTI.mkdir(parents=True, exist_ok=True)
YORUNGE, YON = 36, "descending"
YOK = -32768

cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
its = [i for i in cat.search(collections=["sentinel-1-rtc"], bbox=o.BBOX_LL, datetime="2025-12-01/2026-11-30").items()
       if i.properties.get("sat:relative_orbit") == YORUNGE and i.properties.get("sat:orbit_state") == YON]
gunler = {}
for i in its:
    gunler.setdefault(i.properties["datetime"][:10], []).append(i)
print(f"{len(its)} sahne, {len(gunler)} gün (yörünge {YORUNGE}, {YON})", flush=True)

_tok = [None, 0.0]


def jeton():
    if time.time() - _tok[1] > 1800:
        _tok[0] = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc", timeout=60).json()["token"]
        _tok[1] = time.time()
    return _tok[0]


def oku(items, bant):
    out = np.zeros((o.H, o.W), np.float32)
    for it in items:                      # aynı gün iki parça olabilir: boş yerleri doldur
        a = o._oku(it.assets[bant].href + "?" + jeton(), Resampling.bilinear, np.float32)
        out = np.where(out > 0, out, a)
    db = np.full(out.shape, YOK, np.int16)
    ok = out > 0
    db[ok] = np.clip(np.round(1000 * np.log10(out[ok])), -10000, 10000).astype(np.int16)   # 100 x dB
    return db, float(ok.mean())


ozet_yol = CIKTI / "ozet.json"
ozet = json.loads(ozet_yol.read_text(encoding="utf-8")) if ozet_yol.exists() else {}
for n, (t, items) in enumerate(sorted(gunler.items()), 1):
    hedef = CIKTI / f"{t}.tif"
    if hedef.exists():
        continue
    t0 = time.time()
    vv, okv = oku(items, "vv")
    vh, okh = oku(items, "vh")
    gecici = hedef.with_suffix(".tmp.tif")
    with rasterio.open(gecici, "w", **{**o.PROFIL, "count": 2, "dtype": "int16", "nodata": YOK, "predictor": 2}) as d:
        d.write(np.stack([vv, vh]))
        d.set_band_description(1, "VV_dBx100"); d.set_band_description(2, "VH_dBx100")
    gecici.replace(hedef)
    ozet[t] = {"sahneler": [i.id for i in items], "kapsama": round(min(okv, okh), 3)}
    ozet_yol.write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{n}/{len(gunler)}] {t} kapsama %{100 * min(okv, okh):.0f} ({time.time() - t0:.0f} sn)", flush=True)
print(f"BİTTİ | {len(ozet)} gün", flush=True)
