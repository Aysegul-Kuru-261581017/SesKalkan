"""
SesKalkan - Türkçe sahte ses üretimi (MSI 2 Görev 4, XTTS v2).

.venv_xtts ortamında çalışır:
    .venv_xtts\\Scripts\\python.exe turkce_sahte_uret.py

Girdi : kayitlar/k1, kayitlar/k2, kayitlar/k3
        (k1_01 ... k1_20 ve k1_referans; m4a, wav ya da mp3)
Çıktı : turkce_veri/sahte_ham/k1_01.wav ... (XTTS çıktısı, 24 kHz)
        turkce_veri/referans/k1.wav           (dönüştürülmüş referans)

Sahte sesler YALNIZCA o kişinin referans paragrafından üretilir; test edilen
20 cümle referans olarak kullanılmaz. Dil: tr. Her cümle için ayrı seed
(42'den türetilir), tekrar çalıştırınca aynı sesler çıkar.

GİZLİLİK: kayitlar/ ve turkce_veri/ ekip üyelerinin gerçek sesleri ve
bunlardan üretilmiş sahteler içerir. GitHub'a, WhatsApp'a ya da ekip dışına
gönderilmez (.gitignore bunları dışarıda tutar).

XTTS v2 modeli Coqui Public Model License (CPML) altındadır; yalnızca ticari
olmayan kullanım. Bu betik lisansın kabul edildiğini varsayar.
"""
import os

os.environ.setdefault("COQUI_TOS_AGREED", "1")

import truststore

truststore.inject_into_ssl()

import subprocess
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def _wav_oku(yol, *args, **kwargs):
    """torchaudio.load yerine: torchcodec Windows'ta ffmpeg DLL'leri istiyor.
    Referans dosyalar önce ffmpeg ile WAV'a çevrildiği için soundfile yeterli."""
    x, sr = sf.read(str(yol), dtype="float32", always_2d=True)
    return torch.from_numpy(x.T.copy()), sr


torchaudio.load = _wav_oku

import shutil

def _ffmpeg_bul():
    """ffmpeg PATH'te yoksa (PATH yenilenmemiş pencere) winget'in kurduğu yere bak."""
    yol = shutil.which("ffmpeg")
    if yol:
        return yol
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet"
    adaylar = sorted((winget / "Packages").glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"))
    if adaylar:
        return str(adaylar[-1])
    raise SystemExit("ffmpeg bulunamadı: winget install --id Gyan.FFmpeg ile kurun.")


FFMPEG = _ffmpeg_bul()

SEED = 42
KONUSMACILAR = ("k1", "k2", "k3")
CUMLELER = [
    "Anne, ben kaza yaptım, acilen paraya ihtiyacım var.",
    "Telefonum bozuldu, bu numaradan arıyorum, kimseye söyleme.",
    "Hesabınızda şüpheli bir işlem tespit ettik, doğrulama kodunu söyler misiniz?",
    "Ben emniyetten arıyorum, adınız bir soruşturmada geçiyor.",
    "Baba, hemen şu hesaba para gönderebilir misin?",
    "Kargonuz gümrükte bekliyor, ücreti bugün ödemeniz gerekiyor.",
    "Yarın sabah dokuzda toplantımız var, unutma.",
    "Bugün hava çok güzel, akşam yürüyüşe çıkalım mı?",
    "Markete uğrayıp ekmek ve süt alır mısın?",
    "Sınavım perşembe günü, bu hafta çok yoğunum.",
    "Otobüs yine gecikti, biraz geç kalacağım.",
    "Hafta sonu dedemleri ziyarete gideceğiz.",
    "Kütüphanede ders çalışıyorum, sonra ararım.",
    "Yeni telefonun kamerası gerçekten çok iyi.",
    "Akşam yemeğinde mercimek çorbası var.",
    "Faturayı ödedim, makbuzu sana gönderiyorum.",
    "Kardeşimin doğum günü için pasta sipariş ettim.",
    "Toplantı linkini e-posta ile paylaştım.",
    "Şifremi unuttum, yeni bir şifre oluşturmam gerekiyor.",
    "Görüşmek üzere, kendine iyi bak.",
]


def bul(klasor: Path, ad: str) -> Path:
    adaylar = [p for p in klasor.glob(ad + ".*") if p.suffix.lower() in
               (".m4a", ".wav", ".mp3", ".aac", ".ogg", ".flac", ".opus", ".3gp", ".amr")]
    if len(adaylar) != 1:
        raise SystemExit(f"{klasor / ad}.*: {len(adaylar)} dosya bulundu (1 bekleniyor)")
    return adaylar[0]


def main():
    kayitlar = Path("kayitlar")
    cikti = Path("turkce_veri/sahte_ham")
    ref_klasor = Path("turkce_veri/referans")
    cikti.mkdir(parents=True, exist_ok=True)
    ref_klasor.mkdir(parents=True, exist_ok=True)

    eksik = [k for k in KONUSMACILAR if not (kayitlar / k).is_dir()]
    if eksik:
        sys.exit(f"Eksik konuşmacı klasörleri: {eksik} (kayitlar/k1 gibi olmalı)")

    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")

    for k in KONUSMACILAR:
        ref = ref_klasor / f"{k}.wav"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i",
                        str(bul(kayitlar / k, f"{k}_referans")),
                        "-ac", "1", "-ar", "22050", str(ref)], check=True)
        for i, metin in enumerate(CUMLELER, 1):
            hedef = cikti / f"{k}_{i:02d}.wav"
            if hedef.exists():
                continue
            torch.manual_seed(SEED * 1000 + KONUSMACILAR.index(k) * 100 + i)
            tts.tts_to_file(text=metin, speaker_wav=str(ref), language="tr",
                            file_path=str(hedef))
            print(f"üretildi: {hedef}", flush=True)
    print("Bitti:", len(list(cikti.glob("*.wav"))), "sahte ses")


if __name__ == "__main__":
    main()
