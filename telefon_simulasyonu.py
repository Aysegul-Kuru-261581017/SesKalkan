"""
SesKalkan - telefon hattı simülasyonu.

Temiz bir sesi (16 kHz, tek kanal) telefon hattından geçmiş gibi bozar ve
yine 16 kHz olarak geri verir. Adımlar:

  1. 16 kHz -> 8 kHz (dar bant telefon örnekleme hızı)
  2. Arka plan gürültüsü (beyaz gürültü, SNR 15-30 dB arası)
  3. Telefon bant geçiren filtresi (300-3400 Hz)
  4. Telefon kodeği: G.711 (mu-law ya da A-law, 8 bit)
  5. Paket kaybı: 20 ms'lik paketlerin %1-5'i kaybolur (sessizlikle doldurulur)
  6. 8 kHz -> 16 kHz (modeller 16 kHz bekliyor; bant yine 4 kHz'de kalır)

Bütün rastgele seçimler (SNR, kodek türü, kayıp oranı, gürültü, kaybolan
paketler) dosya adından ve SEED=42'den türetilen ayrı bir üreteçle yapılır.
Aynı dosya adı + aynı ses -> her bilgisayarda aynı çıktı. Dosyaların işlenme
sırası sonucu değiştirmez.

AYARLARI DEĞİŞTİRMEYİN: iki MSI'ın aynı dosyaları üretmesi buna bağlı.

Kodek G.711 bu betiğin içinde numpy ile yazıldı; ffmpeg gerekmez ve sonuç
ffmpeg sürümüne bağlı olmaz.

Komut satırından kullanım (ör. Türkçe test sesleri için, girdi 16 kHz mono WAV):
    python telefon_simulasyonu.py girdi.wav cikti.wav
    python telefon_simulasyonu.py girdi_klasoru/ cikti_klasoru/
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

SEED = 42
SR = 16000            # girdi ve çıktı örnekleme hızı
SR_TEL = 8000         # telefon hattı örnekleme hızı
SNR_ARALIK = (15.0, 30.0)       # dB
BANT = (300.0, 3400.0)          # Hz
PAKET_MS = 20
KAYIP_ARALIK = (0.01, 0.05)     # paket kaybı oranı
KODEKLER = ("ulaw", "alaw")

_SOS = butter(4, BANT, btype="bandpass", fs=SR_TEL, output="sos")


def dosya_rng(anahtar: str, amac: str = "telefon") -> np.random.Generator:
    """Dosya adına özel, tekrarlanabilir rastgele sayı üreteci.

    Python'un hash() fonksiyonu her çalıştırmada değiştiği için sha256 kullanılır.
    """
    h = hashlib.sha256(f"{SEED}:{amac}:{anahtar}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ---- G.711 (ITU-T) --------------------------------------------------------
def _ulaw(x: np.ndarray) -> np.ndarray:
    mu = 255.0
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1.0) * 127.5) / 127.5 - 1.0          # 8 bit (256 seviye)
    return np.sign(q) * np.expm1(np.abs(q) * np.log1p(mu)) / mu


def _alaw(x: np.ndarray) -> np.ndarray:
    A = 87.6
    lnA = 1.0 + np.log(A)
    ax = np.abs(x)
    y = np.where(ax < 1.0 / A, A * ax / lnA,
                 (1.0 + np.log(np.maximum(A * ax, 1e-12))) / lnA)
    y = np.sign(x) * y
    q = np.round((y + 1.0) * 127.5) / 127.5 - 1.0
    aq = np.abs(q)
    z = np.where(aq < 1.0 / lnA, aq * lnA / A, np.exp(aq * lnA - 1.0) / A)
    return np.sign(q) * z


def telefon_simule(x: np.ndarray, anahtar: str) -> np.ndarray:
    """x: 16 kHz tek kanal float sinyal (-1..1). anahtar: dosya adı (uzantısız).

    Dönen: aynı uzunlukta 16 kHz float32 sinyal.
    """
    rng = dosya_rng(anahtar)
    # Parametreler hep aynı sırayla çekilir (sıra değişirse sonuç değişir).
    snr_db = rng.uniform(*SNR_ARALIK)
    kodek = KODEKLER[int(rng.integers(len(KODEKLER)))]
    kayip_orani = rng.uniform(*KAYIP_ARALIK)

    n = len(x)
    x = np.asarray(x, dtype=np.float64)

    # 1) 8 kHz'e indir
    y = resample_poly(x, 1, 2)

    # 2) gürültü
    guc = np.mean(y ** 2)
    if guc < 1e-10:
        guc = 1e-10
    gurultu = rng.standard_normal(len(y)) * np.sqrt(guc / (10.0 ** (snr_db / 10.0)))
    y = y + gurultu

    # 3) telefon bandı
    y = sosfilt(_SOS, y)
    y = np.clip(y, -1.0, 1.0)

    # 4) kodek
    y = _ulaw(y) if kodek == "ulaw" else _alaw(y)

    # 5) paket kaybı
    p = SR_TEL * PAKET_MS // 1000
    n_paket = int(np.ceil(len(y) / p))
    kayip = rng.random(n_paket) < kayip_orani
    for i in np.flatnonzero(kayip):
        y[i * p:(i + 1) * p] = 0.0

    # 6) 16 kHz'e geri çık
    z = resample_poly(y, 2, 1)
    if len(z) < n:
        z = np.pad(z, (0, n - len(z)))
    z = np.clip(z[:n], -1.0, 1.0)
    return z.astype(np.float32)


def float_to_int16(x: np.ndarray) -> np.ndarray:
    """WAV'a yazmak için kendi nicemlememiz (kütüphane sürümünden bağımsız)."""
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def _dosya_isle(girdi: Path, cikti: Path) -> None:
    import soundfile as sf
    x, sr = sf.read(str(girdi), dtype="float64", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{girdi}: {sr} Hz; önce 16 kHz'e çevirin.")
    x = x.mean(axis=1)
    y = telefon_simule(x, girdi.stem)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(cikti), float_to_int16(y), SR, subtype="PCM_16")


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 1
    girdi, cikti = Path(argv[1]), Path(argv[2])
    if girdi.is_dir():
        dosyalar = sorted(girdi.glob("*.wav"))
        for f in dosyalar:
            _dosya_isle(f, cikti / f.name)
        print(f"{len(dosyalar)} dosya işlendi -> {cikti}")
    else:
        _dosya_isle(girdi, cikti)
        print(f"Yazıldı: {cikti}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
