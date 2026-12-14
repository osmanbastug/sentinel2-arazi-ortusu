"""37 - Yayın görselleri (README ve paylaşım için). Altlık yok; yalnızca Sentinel-2, WorldCover ve kendi haritamız.

Çıktı (gorseller/):
  08_ana_gorsel.png       2400 px: uydu görüntüsü | WorldCover 2021 | son harita
  09_dikey.png            1200x1500: son harita + başlık rakamı
  10_sinif_dogrulugu.png  sınıf bazında kullanıcı/üretici doğruluğu, %95 güven aralığıyla
Sayılar modeller/hakem2_dogruluk.json'dan okunur, elle yazılmaz.
"""
from pathlib import Path
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": "#1d1d1b"})
KOK = Path(__file__).resolve().parents[1]
HZ, GOR = KOK / "veri" / "hazir26", KOK / "gorseller"
kd = json.loads((KOK / "hakem2" / "kartlar.json").read_text(encoding="utf-8"))
SINIF, RENK = kd["sinif"], kd["renk"]
H = json.loads((KOK / "modeller" / "hakem2_dogruluk.json").read_text(encoding="utf-8"))["okumalar"]["KESIN"]
BIZ, WC = H["haritalar"]["tur4"], H["haritalar"]["worldcover"]
yuzde = lambda v: f"%{100 * v:.1f}".replace(".", ",")
MUREKKEP, SOLUK = "#1d1d1b", "#5c5b57"
ATIF = ("Değiştirilmiş Copernicus Sentinel verisi (2025–2026) içerir. "
        "WorldCover: © ESA WorldCover project 2021, CC BY 4.0.")

tablo = np.array([[int(r[i:i + 2], 16) for i in (1, 3, 5)] for r in RENK] + [[255, 255, 255]], np.uint8)
renkli = lambda m: tablo[np.where(m > 7, 8, m)]
kucult = lambda im, n: cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
biz = renkli(np.load(HZ / "t26_tur4_tahmin.npy"))
wc = renkli(np.load(KOK / "veri" / "hazir" / "etiket.npy"))
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
uydu = []
for b in (2, 1, 0):  # kırmızı, yeşil, mavi; Nis–May dönemi
    k = np.asarray(komp[2, b], np.float32)
    lo, hi = np.percentile(k[::4, ::4], [1, 98.5])
    uydu.append((np.clip((k - lo) / (hi - lo), 0, 1) ** 0.85 * 255).astype(np.uint8))
uydu = np.dstack(uydu)
LEJANT = [Patch(color=RENK[i], label=SINIF[i]) for i in range(8)]


def olcek(ax, n, renk, km=5):
    """Sol alta ölçek çubuğu (alan 20 km)."""
    w = n * km / 20
    ax.add_patch(Rectangle((n * .03 - 8, n * .925), w + 16, n * .06, color="white", alpha=.85, lw=0))
    ax.plot([n * .03, n * .03 + w], [n * .972] * 2, color=renk, lw=3, solid_capstyle="butt")
    ax.text(n * .03 + w / 2, n * .962, f"{km} km", ha="center", va="bottom", fontsize=13, color=renk)


# --- 1) ana görsel ---
fig, ax = plt.subplots(1, 3, figsize=(24, 10.3), dpi=100, facecolor="white")
fig.subplots_adjust(left=.012, right=.988, top=.83, bottom=.125, wspace=.02)
for a, im, ad, alt in zip(ax, (uydu, wc, biz), ("Uydudan görünen", "Hazır harita (ESA WorldCover 2021)", "Bizim harita (2026)"),
                          ("Sentinel-2, Nisan–Mayıs 2026", f"480 kör noktada doğruluk {yuzde(WC['genel'][0])}",
                           f"480 kör noktada doğruluk {yuzde(BIZ['genel'][0])}")):
    a.imshow(kucult(im, 1000), interpolation="antialiased"); a.axis("off")
    a.text(0, 1.052, ad, transform=a.transAxes, fontsize=23, fontweight="semibold", va="bottom")
    a.text(0, 1.012, alt, transform=a.transAxes, fontsize=18, color=SOLUK, va="bottom")
olcek(ax[0], 1000, MUREKKEP)
fig.text(.012, .965, "Seyrek–Menemen çevresinin arazi örtüsü, 20 × 20 km", fontsize=30, fontweight="bold", va="center")
fig.legend(handles=LEJANT, loc="center", bbox_to_anchor=(.5, .083), ncol=8, frameon=False, fontsize=19, handlelength=1.1, columnspacing=1.8)
fig.text(.012, .022, ATIF + f" Doğruluk: tek sınıf verilebilen {H['kullanilan_nokta']} nokta, alan ağırlıklı, görüntü yorumuyla; saha ölçümü değil.",
         fontsize=14.5, color=SOLUK, va="center")
fig.savefig(GOR / "08_ana_gorsel.png"); plt.close(fig)

# --- 2) dikey ---
fig = plt.figure(figsize=(12, 15), dpi=100, facecolor="white")
fig.text(.04, .965, "Bu haritayı yapay zekâ uydu görüntüsünden çizdi", fontsize=32, fontweight="bold", va="center")
fig.text(.04, .929, "Seyrek–Menemen çevresi, 20 × 20 km, 2026", fontsize=23, color=SOLUK, va="center")
a = fig.add_axes([.04, .172, .92, .736]); a.imshow(kucult(biz, 1104), interpolation="antialiased"); a.axis("off")
olcek(a, 1104, MUREKKEP)
fig.legend(handles=LEJANT, loc="center", bbox_to_anchor=(.5, .135), ncol=4, frameon=False, fontsize=20, handlelength=1.1, columnspacing=2)
fig.text(.04, .071, f"Doğruluk {yuzde(BIZ['genel'][0])}", fontsize=27, fontweight="bold", va="center")
fig.text(.33, .071, f"Aynı noktalarda hazır harita WorldCover 2021: {yuzde(WC['genel'][0])}", fontsize=20, color=SOLUK, va="center")
fig.text(.04, .031, f"480 kör noktanın tek sınıf verilebilen {H['kullanilan_nokta']} tanesiyle, görüntü yorumuyla ölçüldü; saha ölçümü değil.\n"
         "Değiştirilmiş Copernicus Sentinel verisi (2025–2026) içerir.", fontsize=14.5, color=SOLUK, va="center", linespacing=1.5)
fig.savefig(GOR / "09_dikey.png"); plt.close(fig)

# --- 3) sınıf doğruluğu ---
MAVI, GRI = "#2a78d6", "#85837d"
sira = sorted(range(8), key=lambda i: BIZ["sinif"][SINIF[i]]["UA"][0])
fig, ax = plt.subplots(1, 2, figsize=(16, 9.6), dpi=110, sharey=True, facecolor="white")
fig.subplots_adjust(left=.115, right=.975, top=.765, bottom=.125, wspace=.07)
for a, olcu, bas in zip(ax, ("UA", "PA"), ("Haritada o sınıf denen yer\ngerçekten öyle mi?", "Gerçekte o sınıf olan yeri\nharita buluyor mu?")):
    for y, i in enumerate(sira):
        for h, renk, dy, isaret in ((BIZ, MAVI, .15, "o"), (WC, GRI, -.15, "D")):
            o, lo, hi = h["sinif"][SINIF[i]][olcu]
            a.plot([100 * lo, 100 * hi], [y + dy] * 2, color=renk, lw=2.4, alpha=.5, solid_capstyle="round")
            a.plot(100 * o, y + dy, isaret, color=renk, ms=11 if isaret == "o" else 8.5, mec="white", mew=1.5, zorder=3)
    a.set_xlim(-2, 102); a.set_ylim(-.6, 7.6); a.set_xticks(range(0, 101, 25), [f"%{v}" for v in range(0, 101, 25)], fontsize=15, color=SOLUK)
    a.set_yticks(range(8), [SINIF[i] for i in sira], fontsize=18, color=MUREKKEP)
    a.grid(axis="x", color="#e4e3df", lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
    a.set_title(bas, fontsize=18, loc="left", pad=10, color=MUREKKEP, linespacing=1.3)
fig.text(.015, .955, "Sınıf sınıf doğruluk: bizim harita ve WorldCover 2021", fontsize=26, fontweight="bold", va="center")
fig.legend(handles=[Line2D([], [], color=MAVI, marker="o", ms=11, lw=2.4, label="Bizim harita (2026)"), Line2D([], [], color=GRI, marker="D", ms=8.5, lw=2.4, label="WorldCover 2021")],
           loc="center left", bbox_to_anchor=(.008, .9), ncol=2, frameon=False, fontsize=17)
fig.text(.015, .038, f"Nokta: tahmin, çizgi: %95 güven aralığı. 480 kör noktanın tek sınıf verilebilen {H['kullanilan_nokta']} tanesi, görüntü yorumuyla; saha ölçümü değil.\n"
         "Sulak alan rakamı yalnızca 15 noktaya dayanıyor. " + ATIF, fontsize=13.5, color=SOLUK, va="center", linespacing=1.5)
fig.savefig(GOR / "10_sinif_dogrulugu.png"); plt.close(fig)
print("yazıldı: 08_ana_gorsel.png, 09_dikey.png, 10_sinif_dogrulugu.png")
