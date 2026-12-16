"""
SesKalkan - Türkçe ön test (MSI 2 Görev 4, ikinci yarı).

Ana ortamda (.venv) çalışır, turkce_sahte_uret.py'den sonra:
    .venv\\Scripts\\python.exe turkce_test.py

1. Gerçek (kayitlar/k*/k*_NN.*) ve sahte (turkce_veri/sahte_ham/k*_NN.wav)
   sesler ffmpeg ile 16 kHz tek kanala çevrilir.
2. Baştaki/sondaki sessizlik kırpılır ve ses seviyesi eşitlenir. Böylece model
   gerçek ile sahteyi sessizlik süresinden ya da ses yüksekliğinden ayırt
   edemez; yalnızca sesin kendisine bakmak zorunda kalır.
3. ASVspoof verisindeki gibi 4 saniyeye getirilir (veri_hazirla.dort_saniye).
4. Telefon kopyası telefon_simulasyonu.py ile çıkarılır. Aynı cümlenin gerçek
   ve sahte versiyonu birebir aynı hat bozulmasını alır (aynı anahtar).
5. Eğitilmiş modeller (wav2vec2 ve CNN; temiz ve telefon) temiz ve telefon
   Türkçe sette test edilir.

Çıktı: turkce_test.csv (model, egitim, test, EER, yakalama_FPR1; yüzde)
       turkce_veri/temiz, turkce_veri/telefon, turkce_veri/etiketler.csv
GİZLİLİK: turkce_veri/ ve kayitlar/ ekip dışına çıkmaz.
"""
import truststore

truststore.inject_into_ssl()

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import csv
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from cnn_egit import SpektrogramCNN, olcutler, skorla as cnn_skorla
from telefon_simulasyonu import SR, float_to_int16, telefon_simule
from turkce_sahte_uret import CUMLELER, FFMPEG, KONUSMACILAR, bul
from veri_hazirla import dort_saniye
from wav2vec2_egit import Wav2Vec2Siniflandirici, skorla as w2v_skorla

HEDEF_DBFS = -26.0


def oku_16k(yol: Path) -> np.ndarray:
    ham = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(yol), "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(ham, dtype=np.float32).astype(np.float64)


def sessizlik_kirp(x: np.ndarray, esik_db=-40.0) -> np.ndarray:
    pencere = SR // 50                         # 20 ms
    n = len(x) // pencere
    if n == 0:
        return x
    enerji = 10 * np.log10(np.mean(x[: n * pencere].reshape(n, pencere) ** 2, axis=1) + 1e-12)
    aktif = np.flatnonzero(enerji > enerji.max() + esik_db)
    bas = max(0, aktif[0] - 5) * pencere       # 100 ms pay
    son = min(n, aktif[-1] + 6) * pencere
    return x[bas:son]


def seviye_esitle(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    y = x * (10 ** (HEDEF_DBFS / 20) / rms)
    return np.clip(y, -1.0, 1.0)


def hazirla():
    kok = Path("turkce_veri")
    satirlar = []
    for kosul in ("temiz", "telefon"):
        (kok / kosul).mkdir(parents=True, exist_ok=True)
    for k in KONUSMACILAR:
        for i in range(1, len(CUMLELER) + 1):
            anahtar = f"{k}_{i:02d}"
            kaynaklar = {"bonafide": bul(Path("kayitlar") / k, anahtar),
                         "spoof": kok / "sahte_ham" / f"{anahtar}.wav"}
            for etiket, yol in kaynaklar.items():
                if not yol.exists():
                    raise SystemExit(f"Eksik: {yol} (önce turkce_sahte_uret.py)")
                x = seviye_esitle(sessizlik_kirp(oku_16k(yol)))
                x = dort_saniye(x, anahtar)
                temiz = float_to_int16(x)
                ad = f"{anahtar}_{'gercek' if etiket == 'bonafide' else 'sahte'}.wav"
                sf.write(kok / "temiz" / ad, temiz, SR, subtype="PCM_16")
                tel = telefon_simule(temiz.astype(np.float64) / 32767.0, anahtar)
                sf.write(kok / "telefon" / ad, float_to_int16(tel), SR, subtype="PCM_16")
                satirlar.append({"dosya": ad, "etiket": etiket, "konusmaci": k})
    with open(kok / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "etiket", "konusmaci"], lineterminator="\n")
        w.writeheader()
        w.writerows(satirlar)
    return satirlar


def yukle(satirlar, kosul):
    x = np.stack([sf.read(f"turkce_veri/{kosul}/{r['dosya']}", dtype="int16")[0]
                  for r in satirlar])
    y = np.array([1 if r["etiket"] == "spoof" else 0 for r in satirlar])
    return torch.from_numpy(x), y


def main():
    satirlar = hazirla()
    n_g = sum(r["etiket"] == "bonafide" for r in satirlar)
    print(f"Türkçe set: {n_g} gerçek + {len(satirlar) - n_g} sahte")
    cihaz = torch.device("cuda")
    testler = {k: yukle(satirlar, k) for k in ("temiz", "telefon")}

    sonuclar = []
    for egitim in ("temiz", "telefon"):
        modeller = []
        yol = Path(f"modeller/w2v2_{egitim}.pt")
        if yol.exists():
            ck = torch.load(yol, map_location="cpu")
            m = Wav2Vec2Siniflandirici(ck["model_adi"])
            m.load_state_dict(ck["agirlik"])
            modeller.append(("wav2vec2", m.to(cihaz), w2v_skorla))
        yol = Path(f"modeller/cnn_{egitim}.pt")
        if yol.exists():
            m = SpektrogramCNN()
            m.load_state_dict(torch.load(yol, map_location="cpu"))
            modeller.append(("CNN", m.to(cihaz), cnn_skorla))
        for ad, m, skorla in modeller:
            for test, (xt, yt) in testler.items():
                eer, yak = olcutler(yt, skorla(m, xt, cihaz))
                print(f"SONUÇ {ad:8s} eğitim={egitim:7s} test={test:7s} "
                      f"EER %{eer:.2f}  yakalama@FPR1 %{yak:.2f}", flush=True)
                sonuclar.append({"model": ad, "egitim": egitim, "test": test,
                                 "EER": f"{eer:.2f}", "yakalama_FPR1": f"{yak:.2f}"})
            del m
            torch.cuda.empty_cache()

    with open("turkce_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "egitim", "test", "EER", "yakalama_FPR1"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(sonuclar)
    print("Yazıldı: turkce_test.csv")


if __name__ == "__main__":
    main()
