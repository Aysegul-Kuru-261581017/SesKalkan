"""
SesKalkan - ASVspoof 2019 LA'dan ön deney verisini hazırlar.

Çıktı (MSI 2 devir belgesindeki yapı):
    hazir_veri/
      egitim/temiz/    egitim/telefon/
      test/temiz/      test/telefon/
      etiketler.csv    (dosya, etiket [bonafide/spoof], bolum, saldiri)
      kontrol.txt      (iki bilgisayarı karşılaştırmak için özetler)

- Eğitim: ASVspoof train bölümünden 2000 bonafide + 2000 spoof (A01-A06)
- Test:   ASVspoof eval bölümünden 2000 bonafide + 2000 spoof (A07-A19)
- Spoof sesler saldırı türlerine eşit dağıtılır (artan pay ilk saldırılara).
- Her ses 16 kHz, tek kanal, tam 4 saniye (64000 örnek), 16 bit WAV.
  Uzun sesten 4 sn'lik bir parça kesilir (başlangıç noktası dosyaya özel
  seed'le seçilir), kısa ses kendini tekrar ederek 4 sn'ye tamamlanır.
- Telefon kopyası telefon_simulasyonu.py ile çıkarılır; temiz ve telefon
  klasöründe dosya adları aynıdır.
- Bütün rastgele işlemler SEED=42 ile yapılır; seçim tek bir üreteçle sabit
  sırada, dosya başına işlemler dosya adından türetilen ayrı üreteçle.
  Çalışan işlem sayısı ve işleme sırası sonucu değiştirmez.

AYARLARI DEĞİŞTİRMEYİN: iki MSI'ın aynı dosyaları üretmesi buna bağlı.

Kullanım:
    python veri_hazirla.py --la asvspoof/LA --cikti hazir_veri
"""
import argparse
import csv
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

from telefon_simulasyonu import SEED, SR, dosya_rng, float_to_int16, telefon_simule

SURE_SN = 4
N_ORNEK = SR * SURE_SN
N_BONAFIDE = 2000
N_SPOOF = 2000

BOLUMLER = {
    # bolum adı: (ASVspoof alt klasörü, protokol dosyası)
    "egitim": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "test": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}


def protokol_oku(yol: Path):
    """Satırlar: konusmaci dosya - saldiri etiket."""
    kayitlar = []
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            p = satir.split()
            if len(p) != 5:
                continue
            kayitlar.append({"dosya": p[1], "saldiri": p[3], "etiket": p[4]})
    kayitlar.sort(key=lambda k: k["dosya"])
    return kayitlar


def alt_kume_sec(kayitlar, rng):
    bona = [k for k in kayitlar if k["etiket"] == "bonafide"]
    spoof = [k for k in kayitlar if k["etiket"] == "spoof"]

    idx = rng.choice(len(bona), size=N_BONAFIDE, replace=False)
    secilen = [bona[i] for i in sorted(idx)]

    saldirilar = sorted({k["saldiri"] for k in spoof})
    taban, artan = divmod(N_SPOOF, len(saldirilar))
    for j, s in enumerate(saldirilar):
        grup = [k for k in spoof if k["saldiri"] == s]
        n = taban + (1 if j < artan else 0)
        idx = rng.choice(len(grup), size=n, replace=False)
        secilen += [grup[i] for i in sorted(idx)]
    secilen.sort(key=lambda k: k["dosya"])
    return secilen


def dort_saniye(x: np.ndarray, anahtar: str) -> np.ndarray:
    if len(x) >= N_ORNEK:
        rng = dosya_rng(anahtar, "kirp")
        bas = int(rng.integers(0, len(x) - N_ORNEK + 1))
        return x[bas:bas + N_ORNEK]
    tekrar = int(np.ceil(N_ORNEK / len(x)))
    return np.tile(x, tekrar)[:N_ORNEK]


def tek_dosya(is_):
    flac, temiz_yol, telefon_yol = is_
    anahtar = Path(flac).stem
    x, sr = sf.read(flac, dtype="float64", always_2d=True)
    if sr != SR:
        raise RuntimeError(f"{flac}: beklenmeyen örnekleme hızı {sr}")
    x = dort_saniye(x.mean(axis=1), anahtar)
    temiz = float_to_int16(x)
    sf.write(temiz_yol, temiz, SR, subtype="PCM_16")
    # Telefon kopyası, diske yazılan (16 bit) temiz sesten üretilir.
    tel = telefon_simule(temiz.astype(np.float64) / 32767.0, anahtar)
    sf.write(telefon_yol, float_to_int16(tel), SR, subtype="PCM_16")
    return anahtar


def sha256_dosya(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--la", default="asvspoof/LA", help="ASVspoof 2019 LA klasörü")
    ap.add_argument("--cikti", default="hazir_veri")
    ap.add_argument("--islem", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="paralel işlem sayısı (sonucu değiştirmez)")
    a = ap.parse_args()

    la = Path(a.la)
    cikti = Path(a.cikti)
    protokol_klasoru = la / "ASVspoof2019_LA_cm_protocols"
    if not protokol_klasoru.is_dir():
        sys.exit(f"Protokol klasörü bulunamadı: {protokol_klasoru}")

    rng = np.random.default_rng(SEED)   # seçim üreteci: önce egitim, sonra test
    satirlar, isler = [], []
    for bolum, (alt, protokol) in BOLUMLER.items():
        secilen = alt_kume_sec(protokol_oku(protokol_klasoru / protokol), rng)
        for kosul in ("temiz", "telefon"):
            (cikti / bolum / kosul).mkdir(parents=True, exist_ok=True)
        for k in secilen:
            ad = k["dosya"] + ".wav"
            isler.append((str(la / alt / "flac" / (k["dosya"] + ".flac")),
                          str(cikti / bolum / "temiz" / ad),
                          str(cikti / bolum / "telefon" / ad)))
            satirlar.append({"dosya": ad, "etiket": k["etiket"],
                             "bolum": bolum, "saldiri": k["saldiri"]})
        n_b = sum(k["etiket"] == "bonafide" for k in secilen)
        print(f"{bolum}: {n_b} bonafide + {len(secilen) - n_b} spoof seçildi")

    eksik = [i[0] for i in isler if not os.path.exists(i[0])]
    if eksik:
        sys.exit(f"{len(eksik)} ses dosyası bulunamadı, örnek: {eksik[0]}")

    print(f"{len(isler)} ses işleniyor ({a.islem} paralel işlem)...")
    with Pool(a.islem) as havuz:
        for i, _ in enumerate(havuz.imap_unordered(tek_dosya, isler, chunksize=16), 1):
            if i % 500 == 0 or i == len(isler):
                print(f"  {i}/{len(isler)}", flush=True)

    etiket_yolu = cikti / "etiketler.csv"
    with open(etiket_yolu, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "etiket", "bolum", "saldiri"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(satirlar)

    # İki bilgisayarı karşılaştırmak için özet
    ozet = {}
    for bolum in BOLUMLER:
        for kosul in ("temiz", "telefon"):
            h = hashlib.sha256()
            for s in satirlar:
                if s["bolum"] == bolum:
                    h.update(sha256_dosya(cikti / bolum / kosul / s["dosya"]).encode())
            ozet[f"{bolum}/{kosul}"] = h.hexdigest()
    with open(cikti / "kontrol.txt", "w", encoding="utf-8") as f:
        f.write(f"etiketler.csv satir (baslik haric): {len(satirlar)}\n")
        f.write(f"etiketler.csv sha256: {sha256_dosya(etiket_yolu)}\n")
        for k, v in ozet.items():
            f.write(f"{k} sha256: {v}\n")
    print(open(cikti / "kontrol.txt", encoding="utf-8").read())
    print("Bitti.")


if __name__ == "__main__":
    main()
