"""
SesKalkan - wav2vec2 ile ön deney (MSI 2 görevi, Görev 3).

Model: facebook/wav2vec2-xls-r-300m. Son katmanın çıktısının zaman ortalaması
alınır, üzerine iki sınıflı doğrusal bir sınıflandırıcı eklenir.
8 GB belleğe sığması için: karışık hassasiyet (bfloat16), batch 16, gradient
checkpointing, gradient birikimi (2 adım -> etkin batch 32); ses kodlayıcı
(feature encoder) dondurulur. RTX 5060'ta en yüksek bellek ~5.9 GB,
bir epoch ~2 dk. Bellek yetmezse: --batch 8 --birikim 4

İki model eğitilir (temiz, telefon); her model temiz ve telefon testinde
değerlendirilir. Ölçütler cnn_egit.py ile birebir aynı fonksiyonla hesaplanır.

Çıktı : wav2vec2_sonuclar.csv (model, egitim, test, EER, yakalama_FPR1; yüzde)
        modeller/w2v2_temiz.pt, modeller/w2v2_telefon.pt
        wav2vec2_egitim_notu.txt
Seed 42. Eğitim verisinin %10'u doğrulama; en iyi doğrulama EER'li epoch saklanır.

Kullanım:
    python wav2vec2_egit.py
    python wav2vec2_egit.py --model facebook/wav2vec2-base   # bellek yetmezse
"""
import truststore

truststore.inject_into_ssl()   # Norton SSL taraması için Windows sertifika deposu

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

from cnn_egit import SEED, etiketleri_oku, olcutler, seed_ayarla, sesleri_yukle


class Wav2Vec2Siniflandirici(nn.Module):
    def __init__(self, model_adi):
        super().__init__()
        # use_kernels=False: transformers internetten ek GPU kodu indirmeye çalışmasın
        self.w2v = Wav2Vec2Model.from_pretrained(model_adi, layerdrop=0.0, use_kernels=False)
        self.w2v.freeze_feature_encoder()
        self.w2v.gradient_checkpointing_enable()
        self.bas = nn.Sequential(nn.Dropout(0.1),
                                 nn.Linear(self.w2v.config.hidden_size, 2))

    def forward(self, ses):                       # ses: (B, 64000) float -1..1
        # wav2vec2 girişi: her ses sıfır ortalama, birim varyans
        ses = (ses - ses.mean(dim=1, keepdim=True)) / (ses.std(dim=1, keepdim=True) + 1e-7)
        h = self.w2v(ses).last_hidden_state       # (B, T, H)
        return self.bas(h.mean(dim=1).float())


@torch.no_grad()
def skorla(model, x, cihaz, batch=16):
    model.eval()
    sk = []
    for i in range(0, len(x), batch):
        b = x[i:i + batch].to(cihaz).float() / 32767.0
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            o = model(b).float()
        sk.append((o[:, 1] - o[:, 0]).cpu())
    return torch.cat(sk).numpy()


def egit(veri, satirlar, kosul, a, cihaz, notlar):
    seed_ayarla()
    x, y = sesleri_yukle(veri, satirlar, "egitim", kosul)

    # cnn_egit.py ile aynı %10 doğrulama ayrımı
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
    print(f"[{kosul}] eğitim {len(ye)} ses, doğrulama {len(yd)} ses", flush=True)

    model = Wav2Vec2Siniflandirici(a.model).to(cihaz)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.w2v.parameters() if p.requires_grad], "lr": a.lr},
        {"params": model.bas.parameters(), "lr": a.lr_bas},
    ], weight_decay=1e-4)
    adim_sayisi = a.epoch * ((len(ye) + a.batch * a.birikim - 1) // (a.batch * a.birikim))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr, a.lr_bas], total_steps=adim_sayisi, pct_start=0.1)
    kayip_fn = nn.CrossEntropyLoss()

    en_iyi, en_iyi_epoch, en_iyi_agirlik = 1e9, -1, None
    t0 = time.time()
    for ep in range(1, a.epoch + 1):
        model.train()
        sira = torch.randperm(len(ye), generator=g)
        toplam, n_batch = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(sira), a.batch):
            j = sira[i:i + a.batch]
            b = xe[j].to(cihaz).float() / 32767.0
            t = ye[j].to(cihaz)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                kayip = kayip_fn(model(b), t)
            (kayip / a.birikim).backward()
            n_batch += 1
            toplam += kayip.item() * len(j)
            if n_batch % a.birikim == 0 or i + a.batch >= len(sira):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch + 1 < adim_sayisi:
                    sched.step()
            if n_batch % 50 == 0:
                print(f"[{kosul}] epoch {ep} batch {n_batch}  kayıp {toplam / (n_batch * a.batch):.4f}"
                      f"  ({time.time() - t0:.0f} sn)", flush=True)
        d_eer, _ = olcutler(yd.numpy(), skorla(model, xd, cihaz))
        print(f"[{kosul}] epoch {ep}/{a.epoch}  kayıp {toplam / len(ye):.4f}  "
              f"doğrulama EER %{d_eer:.2f}  ({(time.time() - t0) / 60:.1f} dk)", flush=True)
        if d_eer < en_iyi:
            en_iyi, en_iyi_epoch = d_eer, ep
            en_iyi_agirlik = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(en_iyi_agirlik)
    Path("modeller").mkdir(exist_ok=True)
    torch.save({"model_adi": a.model, "agirlik": en_iyi_agirlik}, f"modeller/w2v2_{kosul}.pt")
    sure = time.time() - t0
    notlar.append(f"{kosul} eğitim: {a.epoch} epoch, batch {a.batch} x birikim {a.birikim}, "
                  f"lr {a.lr} (sınıflandırıcı {a.lr_bas}), en iyi epoch {en_iyi_epoch} "
                  f"(doğrulama EER %{en_iyi:.2f}), süre {sure / 60:.1f} dk, "
                  f"en yüksek GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", default="hazir_veri")
    ap.add_argument("--model", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--epoch", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)   # RTX 5060'ta 5.9/8 GB
    ap.add_argument("--birikim", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr_bas", type=float, default=1e-3)
    ap.add_argument("--egitimler", default="temiz,telefon")
    ap.add_argument("--cikti", default="wav2vec2_sonuclar.csv")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Ekran kartı görünmüyor; wav2vec2 CPU'da eğitilemez.")
    cihaz = torch.device("cuda")
    print("Cihaz:", torch.cuda.get_device_name(0), "| model:", a.model)
    veri = Path(a.veri)
    satirlar = etiketleri_oku(veri)
    testler = {k: sesleri_yukle(veri, satirlar, "test", k) for k in ("temiz", "telefon")}

    sonuclar = []
    notlar = [f"Model: {a.model}", f"PyTorch {torch.__version__}", "Seed 42",
              "Karışık hassasiyet: bfloat16 autocast; feature encoder dondurulmuş; "
              "gradient checkpointing açık"]
    cikti = Path(a.cikti)
    for egitim_kosulu in a.egitimler.split(","):
        model = egit(veri, satirlar, egitim_kosulu, a, cihaz, notlar)
        for test_kosulu, (xt, yt) in testler.items():
            eer, yak = olcutler(yt.numpy(), skorla(model, xt, cihaz))
            print(f"SONUÇ  eğitim={egitim_kosulu:7s} test={test_kosulu:7s}  "
                  f"EER %{eer:.2f}  yakalama@FPR1 %{yak:.2f}", flush=True)
            sonuclar.append({"model": "wav2vec2", "egitim": egitim_kosulu,
                             "test": test_kosulu, "EER": f"{eer:.2f}",
                             "yakalama_FPR1": f"{yak:.2f}"})
        # her eğitimden sonra ara sonuçları yaz (ikinci eğitim yarıda kalırsa kaybolmasın)
        with open(cikti, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "egitim", "test", "EER", "yakalama_FPR1"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(sonuclar)
        with open("wav2vec2_egitim_notu.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(notlar) + "\nEER ve yakalama_FPR1 yüzde olarak.\n")
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print(f"Yazıldı: {cikti}")


if __name__ == "__main__":
    main()
