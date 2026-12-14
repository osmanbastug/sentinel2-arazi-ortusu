"""02 - Seçilen tarihlerin Sentinel-2 L2A bantlarını çalışma alanına kırpıp indir.

Alan iki paftaya (35SMC + 35SNC) düşüyor; ikisi de aynı UTM diliminde (35N), aynı gün aynı
yörüngeden çekiliyor. Her bant için iki pafta aynı 10 m gride örneklenip birleştiriliyor.
20 m bantlar (kırmızı kenar, SWIR) 10 m'ye çift doğrusal enterpolasyonla, SCL en yakın komşu ile.

Çıktı: veri/s2/<tarih>.tif (10 bant, uint16, yansıma x 10000) ve veri/s2/<tarih>_scl.tif
Ayrıca alan içindeki bulut/gölge/veri-yok yüzdesi: veri/s2/ozet.json
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, os, time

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
CIKTI = KOK / "veri" / "s2"
CIKTI.mkdir(parents=True, exist_ok=True)

# Tarih seçimi: iki paftada da bulut ~%0 olan, mevsimleri temsil eden günler (01 listesinden)
TARIHLER = ["2021-02-26", "2021-04-12", "2021-07-16", "2021-10-29"]

BANTLAR = [  # (Earth Search adı, Sentinel-2 bant kodu)
    ("blue", "B02"), ("green", "B03"), ("red", "B04"),
    ("rededge1", "B05"), ("rededge2", "B06"), ("rededge3", "B07"),
    ("nir", "B08"), ("nir08", "B8A"), ("swir16", "B11"), ("swir22", "B12"),
]

alan = gpd.read_file(KOK / "veri" / "calisma_alani.gpkg")
CRS = alan.crs
x0, y0, x1, y1 = alan.total_bounds
RES = 10
W, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
TR = from_origin(x0, y1, RES, RES)
bbox_ll = alan.to_crs("EPSG:4326").total_bounds.tolist()

cat = Client.open("https://earth-search.aws.element84.com/v1")


def sahneleri_bul(tarih):
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox_ll,
                            datetime=f"{tarih}T00:00:00Z/{tarih}T23:59:59Z").items())
    # her pafta için en yüksek işlem sürümünü (_1 > _0) seç
    secim = {}
    for it in items:
        p = it.properties
        pafta = f'{p["mgrs:utm_zone"]}{p["mgrs:latitude_band"]}{p["mgrs:grid_square"]}'
        if pafta not in secim or it.id > secim[pafta].id:
            secim[pafta] = it
    return list(secim.values())


def oku(href, resampling, dtype):
    for deneme in range(4):
        try:
            with rasterio.open(href) as src, WarpedVRT(
                    src, crs=CRS, transform=TR, width=W, height=H,
                    resampling=resampling, src_nodata=0, nodata=0) as vrt:
                return vrt.read(1).astype(dtype)
        except Exception as e:  # ağ hatasında yeniden dene
            if deneme == 3:
                raise
            print("   tekrar:", href.split("/")[-2:], e)
            time.sleep(3 * (deneme + 1))


def bant_mozaik(items, anahtar, resampling, dtype=np.uint16):
    out = np.zeros((H, W), dtype=dtype)
    for it in items:
        a = oku(it.assets[anahtar].href, resampling, dtype)
        out = np.where(out == 0, a, out)
    return out


def offset(item):
    # İşlem sürümü 04.00 ve sonrasında yansımaya +1000 eklenmiş olur; düzelt.
    # Earth Search bunu çoğu sahnede zaten düzeltiyor (earthsearch:boa_offset_applied=True);
    # o durumda ikinci kez çıkarmak koyu pikselleri (su) 0'a düşürür. İlk sürümde bu hata yapıldı.
    if item.properties.get("earthsearch:boa_offset_applied"):
        return 0
    pb = item.properties.get("s2:processing_baseline", "0")
    try:
        return 1000 if float(pb) >= 4.0 else 0
    except ValueError:
        return 0


ozet = {}
for tarih in TARIHLER:
    hedef = CIKTI / f"{tarih}.tif"
    items = sahneleri_bul(tarih)
    print(f"\n{tarih}: {[i.id for i in items]}")
    offs = {offset(i) for i in items}
    if len(offs) > 1:
        raise RuntimeError(f"{tarih}: paftalar farklı işlem sürümünde, offset karışık")
    off = offs.pop()

    if not hedef.exists():
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=5) as ex:
            isler = {kod: ex.submit(bant_mozaik, items, ad,
                                    Resampling.bilinear if kod not in ("B02", "B03", "B04", "B08") else Resampling.nearest)
                     for ad, kod in BANTLAR}
            yigin = np.stack([isler[kod].result() for _, kod in BANTLAR])
        if off:
            yigin = np.where(yigin > off, yigin - off, 0).astype(np.uint16)
        prof = dict(driver="GTiff", width=W, height=H, count=len(BANTLAR), dtype="uint16",
                    crs=CRS, transform=TR, nodata=0, compress="deflate", predictor=2, tiled=True)
        with rasterio.open(hedef, "w", **prof) as dst:
            dst.write(yigin)
            for i, (_, kod) in enumerate(BANTLAR, 1):
                dst.set_band_description(i, kod)
        scl = bant_mozaik(items, "scl", Resampling.nearest, np.uint8)
        with rasterio.open(CIKTI / f"{tarih}_scl.tif", "w", **{**prof, "count": 1, "dtype": "uint8", "predictor": 1}) as dst:
            dst.write(scl, 1)
        print(f"   indirildi ({time.time() - t0:.0f} sn)")

    with rasterio.open(CIKTI / f"{tarih}_scl.tif") as s:
        scl = s.read(1)
    n = scl.size
    ozet[tarih] = {
        "sahneler": [i.id for i in items],
        "islem_surumu": sorted({i.properties.get("s2:processing_baseline") for i in items}),
        "veri_yok_%": round(100 * np.isin(scl, [0, 1]).sum() / n, 2),
        "bulut_%": round(100 * np.isin(scl, [8, 9, 10]).sum() / n, 2),
        "golge_%": round(100 * (scl == 3).sum() / n, 2),
        "kar_%": round(100 * (scl == 11).sum() / n, 2),
    }
    print("  ", ozet[tarih])

(CIKTI / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nBitti.")
