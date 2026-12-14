"""03 - ESA WorldCover 2021 (v200) etiketini çalışma alanının 10 m gridine indir.

Kaynak: ESA WorldCover, AWS açık veri kovası (CC BY 4.0). Alan iki 3x3 derecelik paftaya
düşüyor (N36E024, N36E027). Pafta EPSG:4326'da; sınıf etiketi olduğu için en yakın komşu
ile UTM 35N gridine örnekleniyor.
"""
from pathlib import Path
import json, os

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "veri" / "etiket"
CIKTI.mkdir(parents=True, exist_ok=True)

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
PAFTALAR = ["N36E024", "N36E027"]

SINIFLAR = {10: "Ağaç örtüsü", 20: "Çalılık", 30: "Çayır/otlak", 40: "Tarım", 50: "Yapılaşmış",
            60: "Çıplak/seyrek bitki", 70: "Kar/buz", 80: "Su", 90: "Sulak alan (otsu)",
            95: "Mangrov", 100: "Yosun/liken"}

alan = gpd.read_file(KOK / "veri" / "calisma_alani.gpkg")
x0, y0, x1, y1 = alan.total_bounds
W, H = int((x1 - x0) / 10), int((y1 - y0) / 10)
TR = from_origin(x0, y1, 10, 10)

out = np.zeros((H, W), np.uint8)
for p in PAFTALAR:
    with rasterio.open(URL.format(p)) as src, WarpedVRT(
            src, crs=alan.crs, transform=TR, width=W, height=H,
            resampling=Resampling.nearest, src_nodata=0, nodata=0) as vrt:
        a = vrt.read(1)
    out = np.where(out == 0, a, out)

with rasterio.open(CIKTI / "worldcover_2021.tif", "w", driver="GTiff", width=W, height=H, count=1,
                   dtype="uint8", crs=alan.crs, transform=TR, nodata=0, compress="deflate", tiled=True) as dst:
    dst.write(out, 1)

deg, say = np.unique(out, return_counts=True)
dagilim = {f"{int(d)} {SINIFLAR.get(int(d), 'veri yok')}": round(100 * c / out.size, 2) for d, c in zip(deg, say)}
(CIKTI / "worldcover_dagilim.json").write_text(json.dumps(dagilim, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in dagilim.items():
    print(f"{k:28s} %{v}")
