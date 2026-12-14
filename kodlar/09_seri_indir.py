"""09 - 2026 tarım yılının (Aralık 2025 – Kasım 2026) bütün kullanılabilir Sentinel-2 günlerini indir.

Neden: 4 tarihle insan (ve model) tarla / otlak / maki ayrımında emin olamadı. Yıl boyu yoğun seri,
her pikselin "yeşillik takvimini" (ekim, hasat, yaz kuruması) gösterir.
Neden 2026: Harita ve referans noktaları güncel yılda olsun (ileride saha doğrulaması mümkün olsun;
WorldCover'da 2022 sonrası yok).

Akış (her gün için): önce SCL (sahne sınıflaması) indirilir; alan içinde bulut/gölge/kar/veri-yok
dışındaki temiz piksel oranı < %50 ise gün atlanır. Yeterliyse 10 bant indirilir.
Çıktı: veri/s2_2026/<tarih>.tif (10 bant uint16), <tarih>_scl.tif, ozet.json (her gün temiz oranı)
Kaldığı yerden devam eder (inen dosyayı tekrar indirmez).
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, time, sys

import numpy as np
import rasterio
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).parent))
import s2_ortak as o

CIKTI = o.KOK / "veri" / "s2_2026"
CIKTI.mkdir(parents=True, exist_ok=True)
OZET = CIKTI / "ozet.json"
BAS, SON = "2025-12-01", "2026-11-30"
ESIK_TEMIZ = 0.50
KIRLI = [0, 1, 3, 8, 9, 10, 11]  # veri yok, bozuk, gölge, bulut (orta/yüksek), sirrus, kar

ozet = json.loads(OZET.read_text(encoding="utf-8")) if OZET.exists() else {}
gunler = o.gunleri_ara(BAS, SON, 60)
print(f"{len(gunler)} aday gün ({BAS} – {SON})", flush=True)

for n, (t, d) in enumerate(gunler.items(), 1):
    items = list(d.values())
    hedef = CIKTI / f"{t}.tif"
    if t in ozet and (hedef.exists() or not ozet[t]["kullanildi"]):
        continue
    t0 = time.time()
    scl_yol = CIKTI / f"{t}_scl.tif"
    if scl_yol.exists():
        with rasterio.open(scl_yol) as s:
            scl = s.read(1)
    else:
        scl = o.mozaik(items, "scl", Resampling.nearest, np.uint8)
        with rasterio.open(scl_yol, "w", **{**o.PROFIL, "count": 1, "dtype": "uint8"}) as dst:
            dst.write(scl, 1)
    temiz = float(1 - np.isin(scl, KIRLI).mean())
    kayit = {"sahneler": [i.id for i in items], "temiz_oran": round(temiz, 3), "kullanildi": temiz >= ESIK_TEMIZ}
    if kayit["kullanildi"] and not hedef.exists():
        with ThreadPoolExecutor(max_workers=5) as ex:
            isler = {kod: ex.submit(o.mozaik, items, ad, o.bant_kodu(kod)) for ad, kod in o.BANTLAR}
            yigin = np.stack([isler[kod].result() for _, kod in o.BANTLAR])
        gecici = hedef.with_suffix(".tmp.tif")
        with rasterio.open(gecici, "w", **{**o.PROFIL, "count": 10, "dtype": "uint16", "predictor": 2}) as dst:
            dst.write(yigin)
            for i, (_, kod) in enumerate(o.BANTLAR, 1):
                dst.set_band_description(i, kod)
        gecici.replace(hedef)  # yarıda kalırsa bozuk dosya kalmasın
    ozet[t] = kayit
    OZET.write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{n}/{len(gunler)}] {t} temiz %{100 * temiz:.0f} -> "
          f"{'indirildi' if kayit['kullanildi'] else 'atlandı'} ({time.time() - t0:.0f} sn)", flush=True)

kul = [t for t, k in ozet.items() if k["kullanildi"]]
print(f"BİTTİ | kullanılabilir gün: {len(kul)} / {len(ozet)}", flush=True)
