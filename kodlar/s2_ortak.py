"""s2_ortak.py - Sentinel-2 arama ve alan kırpma işlevleri (02'den ayrıştırıldı, 09 ve sonrası kullanır).

Earth Search (AWS) sentinel-2-l2a. Alan iki paftaya düşüyor (35SMC + 35SNC), ikisi de UTM 35N;
her bant iki paftadan aynı 10 m gride örneklenip birleştirilir.
Not: Earth Search çoğu sahnede +1000 yansıma kaydırmasını zaten düzeltiyor
(earthsearch:boa_offset_applied). Tekrar çıkarmak koyu pikselleri 0'a düşürür (tur 0'da yaşandı).
"""
from pathlib import Path
import os, time

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from pystac_client import Client

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")

KOK = Path(__file__).resolve().parents[1]
BANTLAR = [("blue", "B02"), ("green", "B03"), ("red", "B04"), ("rededge1", "B05"), ("rededge2", "B06"),
           ("rededge3", "B07"), ("nir", "B08"), ("nir08", "B8A"), ("swir16", "B11"), ("swir22", "B12")]
ON_M = {"B02", "B03", "B04", "B08"}

alan = gpd.read_file(KOK / "veri" / "calisma_alani.gpkg")
CRS = alan.crs
x0, y0, x1, y1 = alan.total_bounds
W, H = int(round((x1 - x0) / 10)), int(round((y1 - y0) / 10))
TR = from_origin(x0, y1, 10, 10)
BBOX_LL = alan.to_crs("EPSG:4326").total_bounds.tolist()
PROFIL = dict(driver="GTiff", width=W, height=H, crs=CRS, transform=TR, nodata=0,
              compress="deflate", tiled=True)

_cat = None


def katalog():
    global _cat
    if _cat is None:
        _cat = Client.open("https://earth-search.aws.element84.com/v1")
    return _cat


def gunleri_ara(bas, son, tavan_bulut=60):
    """Tarih -> {pafta: item} (her paftada en yüksek işlem sürümü). Paftalardan biri eksikse gün atlanır."""
    gunler = {}
    for it in katalog().search(collections=["sentinel-2-l2a"], bbox=BBOX_LL, datetime=f"{bas}/{son}",
                               query={"eo:cloud_cover": {"lt": tavan_bulut}}, max_items=2000).items():
        p = it.properties
        pafta = f'{p["mgrs:utm_zone"]}{p["mgrs:latitude_band"]}{p["mgrs:grid_square"]}'
        g = gunler.setdefault(p["datetime"][:10], {})
        if pafta not in g or it.id > g[pafta].id:
            g[pafta] = it
    return {t: g for t, g in sorted(gunler.items()) if len(g) == 2}


def _oku(href, resampling, dtype):
    for deneme in range(5):
        try:
            with rasterio.open(href) as src, WarpedVRT(src, crs=CRS, transform=TR, width=W, height=H,
                                                       resampling=resampling, src_nodata=0, nodata=0) as vrt:
                return vrt.read(1).astype(dtype)
        except Exception as e:
            if deneme == 4:
                raise
            time.sleep(3 * (deneme + 1))


def offset(it):
    """Bir sahnenin yansıma kaydırması (pafta bazında; aynı gün iki pafta farklı olabiliyor)."""
    p = it.properties
    if p.get("earthsearch:boa_offset_applied"):
        return 0
    try:
        return 1000 if float(p.get("s2:processing_baseline", "0")) >= 4.0 else 0
    except ValueError:
        return 0


def mozaik(items, anahtar, resampling, dtype=np.uint16):
    out = np.zeros((H, W), dtype=dtype)
    for it in items:
        a = _oku(it.assets[anahtar].href, resampling, dtype)
        off = offset(it) if anahtar != "scl" else 0
        if off:
            a = np.where(a > off, a - off, np.where(a > 0, 1, 0)).astype(dtype)  # 0 = veri yok kalsın
        out = np.where(out == 0, a, out)
    return out


def bant_kodu(kod):
    return Resampling.nearest if kod in ON_M else Resampling.bilinear
