"""
SesKalkan - spektrogram tabanlı küçük CNN ile ön deney (MSI 1).

İki model eğitilir: temiz sesle ve telefon kalitesindeki sesle. Her model hem
temiz hem telefon testinde değerlendirilir:
    temiz  -> temiz    : Deney A
    temiz  -> telefon  : Deney B
    telefon -> telefon : Deney C
    telefon -> temiz   : ek sonuç

Girdi : hazir_veri/ (veri_hazirla.py çıktısı)
Çıktı : cnn_sonuclar.csv  (model, egitim, test, EER, yakalama_FPR1)
        modeller/cnn_temiz.pt, modeller/cnn_telefon.pt
        cnn_egitim_notu.txt

EER ve yakalama_FPR1 yüzde olarak yazılır (ör. 3.25 = %3.25).
yakalama_FPR1: gerçek seslerin en fazla %1'i yanlışlıkla "sahte" denirken
sahte seslerin yakalanma oranı.

Eğitim verisinin %10'u doğrulama için ayrılır; en düşük doğrulama EER'li
epoch'un ağırlıkları saklanır. Seed 42.

Kullanım:
    python cnn_egit.py
    python cnn_egit.py --epoch 30 --batch 64
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import roc_curve

SEED = 42
SR = 16000


def seed_ayarla(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def etiketleri_oku(veri: Path):
    with open(veri / "etiketler.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sesleri_yukle(veri: Path, satirlar, bolum, kosul):
    s = [r for r in satirlar if r["bolum"] == bolum]
    x = np.stack([sf.read(str(veri / bolum / kosul / r["dosya"]), dtype="int16")[0]
                  for r in s])
    y = np.array([1 if r["etiket"] == "spoof" else 0 for r in s], dtype=np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


class SpektrogramCNN(nn.Module):
    def __init__(self, n_mels=80):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR, n_fft=512, win_length=400, hop_length=160,
            n_mels=n_mels, f_min=20, f_max=8000)
        self.girdi_norm = nn.BatchNorm2d(1)

        def blok(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.govde = nn.Sequential(blok(1, 16), blok(16, 32), blok(32, 64), blok(64, 128))
        self.bas = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, ses):                       # ses: (B, 64000) float
        with torch.autocast(device_type=ses.device.type, enabled=False):
            m = torch.log(self.mel(ses.float()) + 1e-6).unsqueeze(1)
        return self.bas(self.govde(self.girdi_norm(m)))


def olcutler(y, skor):
    """y: 1=spoof. skor: büyük = daha çok sahte. Dönen: (EER %, yakalama_FPR1 %)."""
    fpr, tpr, _ = roc_curve(y, skor, pos_label=1)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = (fpr[i] + fnr[i]) / 2.0
    yakalama = float(tpr[fpr <= 0.01].max()) if np.any(fpr <= 0.01) else 0.0
    return 100.0 * eer, 100.0 * yakalama


@torch.no_grad()
def skorla(model, x, cihaz, batch=128):
    model.eval()
    sk = []
    for i in range(0, len(x), batch):
        b = x[i:i + batch].to(cihaz).float() / 32767.0
        with torch.autocast(device_type=cihaz.type, dtype=torch.float16,
                            enabled=cihaz.type == "cuda"):
            o = model(b).float()
        sk.append((o[:, 1] - o[:, 0]).cpu())
    return torch.cat(sk).numpy()


def egit(veri, satirlar, kosul, a, cihaz, notlar):
    seed_ayarla()
    x, y = sesleri_yukle(veri, satirlar, "egitim", kosul)

    # sabit, dengeli %10 doğrulama ayrımı
    g = torch.Generator().manual_seed(SEED)
    dogr = []
    for sinif in (0, 1):
        idx = torch.nonzero(y == sinif).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        dogr.append(idx[: len(idx) // 10])
    dogr = torch.cat(dogr)
    maske = torch.ones(len(y), dtype=torch.bool)
    maske[dogr] = False
    xe, ye, xd, yd = x[maske], y[maske], x[dogr], y[dogr]
    print(f"[{kosul}] eğitim {len(ye)} ses, doğrulama {len(yd)} ses")

    model = SpektrogramCNN().to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)
    olcek = torch.amp.GradScaler(enabled=cihaz.type == "cuda")
    kayip_fn = nn.CrossEntropyLoss()

    en_iyi, en_iyi_epoch, en_iyi_agirlik = 1e9, -1, None
    t0 = time.time()
    for ep in range(1, a.epoch + 1):
        model.train()
        sira = torch.randperm(len(ye), generator=g)
        toplam = 0.0
        for i in range(0, len(sira), a.batch):
            j = sira[i:i + a.batch]
            b = xe[j].to(cihaz).float() / 32767.0
            t = ye[j].to(cihaz)
            with torch.autocast(device_type=cihaz.type, dtype=torch.float16,
                                enabled=cihaz.type == "cuda"):
                kayip = kayip_fn(model(b), t)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            toplam += kayip.item() * len(j)
        sched.step()
        d_eer, _ = olcutler(yd.numpy(), skorla(model, xd, cihaz))
        print(f"[{kosul}] epoch {ep:2d}/{a.epoch}  kayıp {toplam / len(ye):.4f}  "
              f"doğrulama EER %{d_eer:.2f}  ({time.time() - t0:.0f} sn)", flush=True)
        if d_eer < en_iyi:
            en_iyi, en_iyi_epoch = d_eer, ep
            en_iyi_agirlik = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(en_iyi_agirlik)
    Path("modeller").mkdir(exist_ok=True)
    torch.save(en_iyi_agirlik, f"modeller/cnn_{kosul}.pt")
    sure = time.time() - t0
    notlar.append(f"{kosul} eğitim: {a.epoch} epoch, batch {a.batch}, lr {a.lr}, "
                  f"en iyi epoch {en_iyi_epoch} (doğrulama EER %{en_iyi:.2f}), "
                  f"süre {sure / 60:.1f} dk")
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", default="hazir_veri")
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cikti", default="cnn_sonuclar.csv")
    a = ap.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", torch.cuda.get_device_name(0) if cihaz.type == "cuda" else "CPU")
    veri = Path(a.veri)
    satirlar = etiketleri_oku(veri)

    testler = {k: sesleri_yukle(veri, satirlar, "test", k) for k in ("temiz", "telefon")}
    sonuclar, notlar = [], [f"Cihaz: {cihaz}", f"PyTorch {torch.__version__}", "Seed 42"]
    for egitim_kosulu in ("temiz", "telefon"):
        model = egit(veri, satirlar, egitim_kosulu, a, cihaz, notlar)
        for test_kosulu, (xt, yt) in testler.items():
            eer, yak = olcutler(yt.numpy(), skorla(model, xt, cihaz))
            print(f"SONUÇ  eğitim={egitim_kosulu:7s} test={test_kosulu:7s}  "
                  f"EER %{eer:.2f}  yakalama@FPR1 %{yak:.2f}")
            sonuclar.append({"model": "CNN", "egitim": egitim_kosulu, "test": test_kosulu,
                             "EER": f"{eer:.2f}", "yakalama_FPR1": f"{yak:.2f}"})

    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "egitim", "test", "EER", "yakalama_FPR1"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(sonuclar)
    with open("cnn_egitim_notu.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(notlar) + "\nEER ve yakalama_FPR1 yüzde olarak.\n")
    print(f"Yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
