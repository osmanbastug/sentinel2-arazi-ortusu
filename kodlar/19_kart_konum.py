"""19 - Kartlara lekenin merkez koordinatını (WGS84) ekler; masada 'H' tuşu OpenStreetMap'i o noktada açar."""
import json, numpy as np
from scipy import ndimage
from pyproj import Transformer
t = Transformer.from_crs(32635, 4326, always_xy=True)
for kl, lf in (("masa", "t26_tur1"), ("masa_2026_tur0", "t26_tur0")):
    p = f"{kl}/kartlar.json"
    d = json.load(open(p, encoding="utf-8"))
    lk = np.load(f"veri/hazir26/{lf}_lekeler.npy")
    mer = ndimage.center_of_mass(np.ones_like(lk), lk, [c["leke"] for c in d["kartlar"]])
    for c, (r, cc) in zip(d["kartlar"], mer):
        lon, lat = t.transform(487750 + (cc + .5) * 10, 4280340 - (r + .5) * 10)
        c["enlem"], c["boylam"] = round(lat, 5), round(lon, 5)
    open(p, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=1))
    print(kl, "ok")
