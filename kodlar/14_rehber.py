"""14 - Sınıf rehberi: her referans sınıfın bu alandan en net örnekleri + yıllık eğrisi + nasıl tanınır.

Örnek seçimi (makine): temiz örnek pikselleri (12_esleme) bitişik lekelere ayrılır; en az 30 piksellik
lekelerden, ortalama eğrisi sınıfın referans eğrisine en yakın olanlar seçilir; aynı 2,5 km'lik
bloktan ikinci örnek alınmaz (örnekler alana yayılsın). Sınıf başına 4 örnek.
Her örnek için 6 dönemin gerçek renk görüntüsü (480 m x 480 m) ve lekenin eğrisi.

Çıktı: masa/rehber_veri.json, masa/rehber/<sınıf>_<n>.png  (sayfa: masa/rehber.html)
"""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parents[1]
HZ = KOK / "veri" / "hazir26"
MASA = KOK / "masa"
(MASA / "rehber").mkdir(parents=True, exist_ok=True)
KESIT, PANEL, N_ORNEK = 64, 140, 4  # KESIT: en küçük kesit (piksel)

ref = json.loads((HZ / "referans.json").read_text(encoding="utf-8"))
REF_AD = ref["ad"]
RENK_REF = ["#1b7f3b", "#8f9b3a", "#c9d66b", "#e8a33c", "#f5c46b", "#d7263d", "#a89f91", "#1f6fd1", "#36b3a8"]
temiz = np.load(HZ / "temiz_ornek.npy")
n24 = np.load(HZ / "ndvi_24.npy", mmap_mode="r")
komp = np.load(HZ / "kompozit.npy", mmap_mode="r")
donem = json.loads((HZ / "donemler.json").read_text(encoding="utf-8"))
_, H, W = n24.shape

# dönem başına germe (kış görüntüleri karanlık kalmasın); B G R sırası (cv2)
germe = [[np.percentile(np.asarray(komp[d, b, ::4, ::4]), [2, 98]) for b in (0, 1, 2)] for d in range(6)]


def rgb_kesit(d, r0, c0, boy):
    k = [np.asarray(komp[d, b, r0:r0 + boy, c0:c0 + boy], np.float32) for b in (0, 1, 2)]
    out = []
    for kanal, (lo, hi) in zip(k, germe[d]):
        out.append((np.clip((kanal - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    return np.dstack(out)


ACIKLAMA = {
    "Ağaç": {"tanim": "Ağaçlık alan: çam, okaliptüs, kavak sırası; ayrıca ZEYTİNLİK ve meyve bahçeleri (seyrek olanlar dahil). "
                      "Kural (8 Aralık 2026 kararı): çok yıllık odunsu ürünler tarım değil ağaç sayılır (WorldCover ile aynı tanım).",
             "grafik": "Sık ağaçlık: yıl boyu yüksek ve düz (0,6–0,8). Seyrek zeytinlik: kışın 0,7 (ağaç altı ot), "
                       "ilkbaharda ANİ düşüş (ağaç altı sürülür/biçilir), yaz boyu 0,3 civarında düz (sadece ağaçlar), kasımda yükselir. Yazın 0,2'nin altına inmez.",
             "goruntu": "Koyu yeşil ya da koyu benekli, pürüzlü doku; zeytinlikte dizi hâlinde benekler, yazın aralarda açık renk toprak. Mevsimle doku değişmez."},
    "Çalılık": {"tanim": "Maki ve çalı: alçak, odunsu bitki. Genelde tepe yamaçlarında, taşlık yerlerde.",
                "grafik": "Ağaca benzer ama daha alçak (0,4–0,6). Yazın düşer, otlak kadar değil.",
                "goruntu": "Koyu yeşil-kahve benekli, düzensiz sınırlar, eğimli arazi. Parsel çizgisi yok."},
    "Çayır/otlak": {"tanim": "Otsu bitki: mera, boş arazi, yol ve kanal kenarı otları, nadasa bırakılmış ve uzun süredir ekilmeyen yerler.",
                    "grafik": "Kış–ilkbahar yeşil (0,6), mayıs sonunda YAVAŞÇA sararır, yaz boyu düşük (0,2–0,3), kasımda yağmurla yeniden yeşerir.",
                    "goruntu": "Yazın sarı-kahve, düzensiz ya da büyük parçalar. Sonbaharda sürülmüş toprak izi YOK."},
    "Tarım (kışlık)": {"tanim": "Kışlık tahıl / yem bitkisi tarlası (buğday, arpa, yonca benzeri). Sonbaharda ekilir, haziranda hasat edilir.",
                       "grafik": "Mart–nisan tepesi (0,7+), mayıs–haziranda hasatla BİRDEN düşer. Ekim–kasımda sürüm sonrası çok düşük, sonra filiz.",
                       "goruntu": "Düzgün kenarlı parsel. İlkbaharda parlak yeşil, yazın açık sarı anız, sonbaharda koyu kahve sürülmüş toprak."},
    "Tarım (yazlık)": {"tanim": "Yazlık sulu ürün tarlası (pamuk, mısır, sebze benzeri). İlkbaharda ekilir, sonbaharda hasat edilir.",
                       "grafik": "Kış–ilkbahar düşük (çıplak toprak), haziranda yükselir, ağustos–eylül tepesi (0,7+), ekimde düşer.",
                       "goruntu": "Düzgün parsel. Yazın çevresi sararmışken o koyu yeşil kalır. Kışın kahverengi toprak."},
    "Yapılaşmış": {"tanim": "Bina, yol, otopark, sanayi, havaalanı pisti gibi kapalı yüzeyler. Bahçeli köy dokusu da buraya girer.",
                   "grafik": "Yıl boyu düşük ve düz (0,1–0,25). Bahçeli yerlerde kışın hafif yükselebilir.",
                   "goruntu": "Gri-beyaz, düzenli doku, çatı ve yol ızgarası. Mevsimle değişmez. Çıplaktan farkı: doku ve düzen."},
    "Çıplak": {"tanim": "Bitkisiz doğal ya da açılmış yüzey: kaya, kum, ocak, hafriyat, tuzla kenarı.",
               "grafik": "Yıl boyu düşük ve düz (0,05–0,2), yapılaşmışa çok benzer.",
               "goruntu": "Tekdüze açık renk (bej, beyaz, açık kahve), bina/yol düzeni yok. Ocaklarda kademeli şekil."},
    "Su": {"tanim": "Deniz, göl, dere, gölet, tuzla havuzlarının sulu kısmı.",
           "grafik": "Yıl boyu sıfırın altında (eksi değerler).",
           "goruntu": "Koyu mavi-siyah. Tuzla havuzları renkli (yeşil, turuncu) görünebilir."},
    "Sulak alan": {"tanim": "Otsu sulak alan: sazlık, bataklık, delta kıyısındaki tuzcul bitkiler. Mevsimsel su basar.",
                   "grafik": "Orta ve dalgalı (0,2–0,45). Su basınca ani düşüşler, kuruyunca yükselişler.",
                   "goruntu": "Su ile bitkinin karışımı; kıyıya, dereye bitişik; parsel yok."},
}

KURALLAR = [
    "<b>Ani düşüş = insan.</b> Eğri birkaç haftada sert düşüyorsa (biçme, hasat, sürüm) orası işleniyor demektir: tarla ya da zeytinlik. "
    "Doğa yavaş değişir: otlak mayıstan itibaren haftalar içinde yavaş sararır, kasımda yavaş yeşerir.",
    "<b>Yazın nereye iniyor?</b> 0,2 ve altı: kurumuş ot, anız ya da çıplak toprak. 0,3 civarında düz: seyrek ağaç (zeytinlik) ya da çalılık. "
    "0,6 ve üstü: sık ağaç ya da sulanan yazlık ürün.",
    "<b>Zeytinlik ve meyve bahçesi = Ağaç</b> (kullanıcı kararı, WorldCover tanımıyla aynı). Tarım sadece her yıl ekilip hasat edilen tarlalardır.",
    "<b>Yaz rengi ve kenar.</b> Yaz boyu tekdüze krem renk ve düzgün kenar: anız (tarım). Benekli sarı-kahve ve düzensiz kenar: otlak.",
    "<b>Referans eğri birebir tutmak zorunda değil.</b> Referanslar ortalamadır (ör. kışlık tarım referansında bazı tarlaların ikinci yaz ürünü yüzünden "
    "ağustos tepesi var). Önemli olan şekil: ne zaman yükseliyor, ne zaman ve nasıl düşüyor.",
    "<b>Emin değilsen boşluk.</b> O alan eğitime girmez; yanlış karar vermekten iyidir.",
]
cm = np.array(ref["karisiklik"])
veri = {"donemler": [a for _, a in donem], "dilimler": ref["dilim_baslangic"], "kurallar": KURALLAR, "siniflar": []}
for r, ad in enumerate(REF_AD):
    lk, n = ndimage.label(temiz == r)
    boy = np.bincount(lk.ravel())
    adaylar = []
    for i, sl in enumerate(ndimage.find_objects(lk), 1):
        if sl is None or boy[i] < 30:
            continue
        m = lk[sl] == i
        e = np.asarray(n24[:, sl[0], sl[1]], np.float32)[:, m].mean(1)
        adaylar.append((float(np.sqrt(((e - np.array(ref["ndvi_medyan"][r])) ** 2).mean())), i, sl, e))
    adaylar.sort(key=lambda a: a[0])
    secilen, bloklar = [], set()
    for d, i, sl, e in adaylar:
        rc, cc = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        blok = (rc // 250, cc // 250)
        if blok in bloklar:
            continue
        bloklar.add(blok); secilen.append((i, sl, e, rc, cc))
        if len(secilen) == N_ORNEK:
            break
    ornekler = []
    for j, (i, sl, e, rc, cc) in enumerate(secilen, 1):
        boyut = int(np.clip(max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * 2.2, KESIT, 120))
        r0 = int(np.clip(rc - boyut // 2, 0, H - boyut)); c0 = int(np.clip(cc - boyut // 2, 0, W - boyut))
        m = (lk[r0:r0 + boyut, c0:c0 + boyut] == i).astype(np.uint8)
        mb = cv2.resize(m, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        kontur, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        paneller = []
        for d in range(6):
            p = cv2.resize(rgb_kesit(d, r0, c0, boyut), (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(p, kontur, -1, (0, 0, 0), 3); cv2.drawContours(p, kontur, -1, (0, 240, 255), 1)
            paneller.append(p)
            paneller.append(np.full((PANEL, 3, 3), 30, np.uint8))
        dosya = f"r{r}_{j}.png"
        ok, buf = cv2.imencode(".png", np.hstack(paneller[:-1]))
        (MASA / "rehber" / dosya).write_bytes(buf.tobytes())
        ornekler.append({"resim": f"rehber/{dosya}", "egri": e.round(3).tolist(), "kenar_m": boyut * 10})
    sira = np.argsort(-cm[r]); karisan = [REF_AD[k] for k in sira if k != r and cm[r, k] > 0][:2]
    veri["siniflar"].append({"ad": ad, "renk": RENK_REF[r], **ACIKLAMA[ad],
                             "medyan": ref["ndvi_medyan"][r], "q25": ref["ndvi_q25"][r], "q75": ref["ndvi_q75"][r],
                             "makine_isabet": ref["sinif_isabet"][r], "en_cok_karistigi": karisan,
                             "ornekler": ornekler})
    print(f"{ad}: {len(ornekler)} örnek (aday leke {len(adaylar)})")

(MASA / "rehber_veri.json").write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
print("Bitti.")
