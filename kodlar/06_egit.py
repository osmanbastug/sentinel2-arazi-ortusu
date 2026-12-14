"""06 - U-Net (ResNet34) ile 8 sınıflı arazi örtüsü eğitimi.

Yol modelinin eğitim hattından (yol_modeli/kodlar/03_egit.py) uyarlandı. Farklar:
- 3 kanal yerine 40 kanal (4 mevsim x 10 bant). İlk katman ImageNet ağırlıklarından uyarlanır (smp yapıyor).
- İkili (yol/değil) yerine 8 sınıf: kayıp = ağırlıklı çapraz entropi + Dice. Nadir sınıflar
  (çalılık, sulak alan) kaybolmasın diye sınıf ağırlığı = 1/sqrt(sıklık).
- Görüntü diskten karo karo okunmuyor; tüm alan (40 x 2000 x 2000) belleğe sığıyor, her adımda
  eğitim bloklarından rastgele 128 x 128 parça kesiliyor. Eğitim dışı piksellerin etiketi 255 (kayba girmez).
- Renk artırması yok (spektral değerler anlamlı); sadece çevirme/döndürme.
- Doğrulama: her epoch sonunda tüm alan kayar pencereyle tahmin edilir, doğrulama bloklarında
  WorldCover ile uyum ölçülür (genel doğruluk, ortalama IoU, sınıf IoU).
  DİKKAT: Bu "WorldCover'a ne kadar benziyor" ölçüsüdür, gerçek doğruluk değildir.

Kullanım: python 06_egit.py [epoch=40] [adim_basina_parca=1000] [etiket=veri/hazir/etiket.npy] [ad=tur0]
"""
from pathlib import Path
import sys, json, time, os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

KOK = Path(__file__).resolve().parents[1]
HAZIR = Path(os.environ.get("HAZIR", KOK / "veri" / "hazir"))  # 2026 aşaması: HAZIR=veri/hazir26
MOD = KOK / "modeller"
MOD.mkdir(exist_ok=True)

EPOCH = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PARCA = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ETIKET = Path(sys.argv[3]) if len(sys.argv) > 3 else HAZIR / "etiket.npy"
AD = sys.argv[4] if len(sys.argv) > 4 else "tur0"
BOY, BATCH, NS = 128, 16, 8
TOHUM = int(os.environ.get("TOHUM", "0"))   # tekrar eğitimlerde farklı tohum: çalıştırmadan çalıştırmaya oynama ölçülür
torch.manual_seed(TOHUM); np.random.seed(TOHUM)
cihaz = "cuda"

ist = json.loads((HAZIR / "istatistik.json").read_text(encoding="utf-8"))
SINIF = ist["sinif_ad"]
x_np = np.load(HAZIR / os.environ.get("GIRDI", "girdi.npy"))   # float16, C x H x W (GIRDI=girdi_indeks.npy: 102 kanal)
y_np = np.load(ETIKET)
bolme = np.load(HAZIR / "bolme.npy")
C, H, W = x_np.shape

y_egt = np.where(bolme == 0, y_np, 255).astype(np.uint8)
X = torch.from_numpy(x_np).to(cihaz)                    # ~320 MB GPU'da
Y = torch.from_numpy(y_egt.astype(np.int64)).to(cihaz)

say = np.bincount(y_egt[y_egt < 255], minlength=NS).astype(np.float64)
agirlik = 1 / np.sqrt(say / say.sum() + 1e-6)
agirlik = torch.tensor(agirlik / agirlik.mean(), dtype=torch.float32, device=cihaz)

# parça kesmek için geçerli sol-üst köşeler: parçanın en az yarısı eğitim pikseli olmalı
gecerli = (y_egt < 255).astype(np.float32)
ii = np.cumsum(np.cumsum(np.pad(gecerli, ((1, 0), (1, 0))), 0), 1)
kose_oran = (ii[BOY:, BOY:] - ii[:-BOY, BOY:] - ii[BOY:, :-BOY] + ii[:-BOY, :-BOY]) / (BOY * BOY)
koseler = np.argwhere(kose_oran[:H - BOY + 1, :W - BOY + 1] >= 0.5)

# Tur 1: kullanıcı kararları eğitim pikselinin ~%1'i; ODAK verilirse partinin ODAK_ORAN'ı bu
# piksellerden birini içeren parçalardan kesilir (yoksa model onları neredeyse hiç görmez).
ODAK = os.environ.get("ODAK")
ODAK_ORAN = float(os.environ.get("ODAK_ORAN", "0.25"))
odak_kose = None
if ODAK:
    op = np.argwhere(np.load(ODAK) & (bolme == 0))
    oc = op - np.random.randint(16, BOY - 16, size=op.shape)       # piksel parçanın içinde, kenara yapışık değil
    oc = np.clip(oc, 0, [H - BOY, W - BOY])
    odak_kose = oc
    print(f"odak: {len(op):,} piksel, partinin %{100 * ODAK_ORAN:.0f}'i odaktan", flush=True)


def parti():
    k = koseler[np.random.randint(len(koseler), size=BATCH)]
    if odak_kose is not None:
        n_o = int(round(BATCH * ODAK_ORAN))
        k[:n_o] = odak_kose[np.random.randint(len(odak_kose), size=n_o)]
    xb = torch.stack([X[:, r:r + BOY, c:c + BOY] for r, c in k]).float()
    yb = torch.stack([Y[r:r + BOY, c:c + BOY] for r, c in k])
    # çevirme / 90 derece döndürme
    if np.random.rand() < 0.5: xb, yb = xb.flip(-1), yb.flip(-1)
    if np.random.rand() < 0.5: xb, yb = xb.flip(-2), yb.flip(-2)
    n = np.random.randint(4)
    return torch.rot90(xb, n, (-2, -1)).contiguous(), torch.rot90(yb, n, (-2, -1)).contiguous()


@torch.no_grad()
def tum_alan_tahmin(model, pencere=512, ortusme=64):
    """Kayar pencereyle tüm alanın sınıf olasılıkları (NS x H x W, float16, CPU)."""
    model.eval()
    olas = torch.zeros((NS, H, W), dtype=torch.float32, device=cihaz)
    adet = torch.zeros((H, W), dtype=torch.float32, device=cihaz)
    adim = pencere - 2 * ortusme
    rs = list(range(0, H - pencere, adim)) + [H - pencere]
    cs = list(range(0, W - pencere, adim)) + [W - pencere]
    agirlik_p = torch.ones((pencere, pencere), device=cihaz)
    agirlik_p[:ortusme // 2] = agirlik_p[-ortusme // 2:] = 0.3
    agirlik_p[:, :ortusme // 2] = agirlik_p[:, -ortusme // 2:] = 0.3
    for r in rs:
        for c in cs:
            xb = X[None, :, r:r + pencere, c:c + pencere].float()
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.softmax(model(xb).float(), 1)[0]
            olas[:, r:r + pencere, c:c + pencere] += p * agirlik_p
            adet[r:r + pencere, c:c + pencere] += agirlik_p
    return (olas / adet).half().cpu()


def olc(tahmin, bolum):
    m = (bolme == bolum) & (y_np < 255)
    t, g = tahmin[m], y_np[m]
    cm = np.bincount(g.astype(np.int64) * NS + t, minlength=NS * NS).reshape(NS, NS)
    iou = np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm) + 1e-9)
    return float(np.diag(cm).sum() / cm.sum()), float(iou.mean()), iou, cm


def ana():
    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=C, classes=NS).to(cihaz)
    dice = smp.losses.DiceLoss("multiclass", from_logits=True, ignore_index=255)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    adim_sayisi = PARCA // BATCH
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCH * adim_sayisi, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    print(f"[{AD}] {C} kanal, {NS} sınıf | {EPOCH} epoch x {adim_sayisi} adım, batch {BATCH}, parça {BOY}px", flush=True)
    print("sınıf ağırlıkları:", dict(zip(SINIF, agirlik.cpu().numpy().round(2))), flush=True)

    gunluk, en_iyi = [], -1
    for ep in range(1, EPOCH + 1):
        t0 = time.time(); model.train(); top = 0.0
        for _ in range(adim_sayisi):
            xb, yb = parti()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(xb)
                kayip = F.cross_entropy(o.float(), yb, weight=agirlik, ignore_index=255) + dice(o, yb)
            scaler.scale(kayip).backward(); scaler.step(opt); scaler.update(); sch.step()
            top += kayip.item()
        olas = tum_alan_tahmin(model)
        tahmin = olas.argmax(0).numpy().astype(np.uint8)
        gd, miou, iou, _ = olc(tahmin, 1)
        kayit = dict(epoch=ep, kayip=round(top / adim_sayisi, 4), dog_genel_dogruluk=round(gd, 4), dog_miou=round(miou, 4),
                     **{f"iou_{s}": round(float(v), 4) for s, v in zip(SINIF, iou)}, dk=round((time.time() - t0) / 60, 2))
        gunluk.append(kayit)
        if miou > en_iyi:
            en_iyi = miou
            torch.save({"model": model.state_dict(), "epoch": ep, "dog_miou": miou, "mimari": "Unet-resnet34",
                        "kanal": C, "sinif": SINIF}, MOD / f"{AD}_en_iyi.pt")
        pd.DataFrame(gunluk).to_csv(MOD / f"{AD}_egitim_gunlugu.csv", index=False)
        print(f"ep {ep:2d}/{EPOCH} | kayıp {kayit['kayip']:.3f} | doğ. genel {gd:.3f} mIoU {miou:.3f} | "
              + " ".join(f"{s[:4]} {v:.2f}" for s, v in zip(SINIF, iou))
              + f" | {kayit['dk']:.1f} dk" + ("  *" if miou == en_iyi else ""), flush=True)

    # en iyi modelle son tahmin + test ölçümü
    ck = torch.load(MOD / f"{AD}_en_iyi.pt", map_location=cihaz)
    model.load_state_dict(ck["model"])
    olas = tum_alan_tahmin(model)
    np.save(HAZIR / f"{AD}_olasilik.npy", olas.numpy())
    tahmin = olas.argmax(0).numpy().astype(np.uint8)
    np.save(HAZIR / f"{AD}_tahmin.npy", tahmin)
    sonuc = {}
    for ad, b in (("dogrulama", 1), ("test", 2)):
        gd, miou, iou, cm = olc(tahmin, b)
        sonuc[ad] = {"genel_dogruluk": round(gd, 4), "miou": round(miou, 4),
                     "sinif_iou": {s: round(float(v), 4) for s, v in zip(SINIF, iou)}, "karisiklik": cm.tolist()}
    sonuc["en_iyi_epoch"] = ck["epoch"]
    sonuc["not"] = "Ölçümler WorldCover 2021 ile UYUMU gösterir; gerçek doğruluk değildir."
    (MOD / f"{AD}_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"BİTTİ | en iyi epoch {ck['epoch']} | test genel {sonuc['test']['genel_dogruluk']:.3f} "
          f"mIoU {sonuc['test']['miou']:.3f}", flush=True)


if __name__ == "__main__":
    ana()
