"""01 - Çalışma alanını tanımla ve bulutsuz Sentinel-2 sahnelerini ara.

Alan: Seyrek (İzmir Bakırçay Üniversitesi) merkezli 20 x 20 km kare, UTM 35N (EPSG:32635).
Katalog: Element84 Earth Search (AWS), sentinel-2-l2a. Açık, anahtar gerektirmez.
Yıl: 2021, çünkü etiket olarak kullanacağımız ESA WorldCover v200 de 2021 yılına ait.
"""
from pathlib import Path
import json

import geopandas as gpd
from shapely.geometry import box, Point
from pystac_client import Client

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "veri"
VERI.mkdir(exist_ok=True)

MERKEZ_LONLAT = (26.9742, 38.5815)  # Seyrek (OSM Nominatim)
YARI_KENAR_M = 10_000
CRS = "EPSG:32635"

# --- alan ---
m = gpd.GeoSeries([Point(MERKEZ_LONLAT)], crs="EPSG:4326").to_crs(CRS).iloc[0]
cx, cy = round(m.x / 10) * 10, round(m.y / 10) * 10  # 10 m gride oturt
alan = gpd.GeoDataFrame({"ad": ["Seyrek_20km"]},
                        geometry=[box(cx - YARI_KENAR_M, cy - YARI_KENAR_M,
                                      cx + YARI_KENAR_M, cy + YARI_KENAR_M)], crs=CRS)
alan.to_file(VERI / "calisma_alani.gpkg", driver="GPKG")
bbox_ll = alan.to_crs("EPSG:4326").total_bounds.tolist()
print("Alan (UTM):", alan.total_bounds.tolist())
print("Alan (lon/lat):", [round(v, 4) for v in bbox_ll])

# --- sahne arama ---
cat = Client.open("https://earth-search.aws.element84.com/v1")
s = cat.search(collections=["sentinel-2-l2a"], bbox=bbox_ll,
               datetime="2021-01-01/2021-12-31",
               query={"eo:cloud_cover": {"lt": 20}}, max_items=500)
kayit = []
for it in s.items():
    p = it.properties
    kayit.append({
        "id": it.id,
        "tarih": p["datetime"][:10],
        "pafta": f'{p.get("mgrs:utm_zone")}{p.get("mgrs:latitude_band")}{p.get("mgrs:grid_square")}',
        "bulut": round(p.get("eo:cloud_cover", -1), 2),
        "veri_yok_yuzde": round(p.get("s2:nodata_pixel_percentage", -1), 2),
    })
kayit.sort(key=lambda r: r["tarih"])
(VERI / "sahne_listesi_2021.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"\n{len(kayit)} sahne (bulut < %20)")
for r in kayit:
    print(f'{r["tarih"]}  {r["pafta"]}  bulut {r["bulut"]:5.2f}  veri-yok {r["veri_yok_yuzde"]:5.2f}  {r["id"]}')
