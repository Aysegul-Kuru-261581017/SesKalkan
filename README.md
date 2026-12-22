# SesKalkan: Telefon Görüşmelerinde Türkçe Ses Klonu Tespiti — Ön Deney

## Proje

SesKalkan, telefon görüşmesinde karşı taraftaki sesin gerçek bir insana mı yoksa yapay zekâ ile
üretilmiş bir ses klonuna mı ait olduğunu tespit etmeyi amaçlayan bir projedir.

Bu depo projenin ön deneyini içerir. Ön deney tek bir soruyu test ediyor: deepfake ses tespit
modelleri telefon hattından geçmiş seste bozuluyor mu, ve model telefon kalitesindeki seslerle
eğitilince bu bozulma azalıyor mu?

## Deney düzeni

| Deney | Eğitim verisi | Test verisi | Ne gösterir |
|---|---|---|---|
| A | Temiz ses | Temiz ses | Referans başarı |
| B | Temiz ses | Telefon kalitesi | Telefon hattı modeli ne kadar bozuyor |
| C | Telefon kalitesi | Telefon kalitesi | Telefon kalitesinde eğitim bu bozulmayı ne kadar gideriyor |
| ek | Telefon kalitesi | Temiz ses | Telefonla eğitilen model temiz seste ne yapıyor |

- **Veri seti:** ASVspoof 2019 LA. Eğitim: `train` bölümünden 2000 gerçek + 2000 sahte (A01–A06).
  Test: `eval` bölümünden 2000 gerçek + 2000 sahte; test sahteleri 13 klonlama yönteminden (A07–A19);
  bunların 11'i eğitimde hiç görülmemiş (A16 ve A19, eğitimdeki A04 ve A06 ile aynı yöntem). Bütün sesler 16 kHz, tek kanal, 4 saniye.
- **Telefon simülasyonu** (`telefon_simulasyonu.py`): 8 kHz'e indirme, arka plan gürültüsü
  (SNR 15–30 dB), 300–3400 Hz telefon bandı, G.711 kodeği (μ-law / A-law), %1–5 paket kaybı
  (20 ms paketler), ardından 16 kHz'e geri çıkma.
- **Modeller:**
  - CNN: log-mel spektrogram üzerinde 4 katmanlı küçük bir evrişimli ağ (`cnn_egit.py`).
  - wav2vec2: `facebook/wav2vec2-xls-r-300m`, zaman ortalaması + iki sınıflı sınıflandırıcı;
    feature encoder dondurulmuş, bfloat16 karışık hassasiyet, gradient checkpointing (`wav2vec2_egit.py`).
- **Ölçütler:** EER (eşit hata oranı, düşük daha iyi) ve gerçek seslerin en fazla %1'ine yanlış
  alarm verilirken sahte seslerin yakalanma oranı (`yakalama_FPR1`). Değerler yüzde olarak.
- **Tekrarlanabilirlik:** Bütün rastgele işlemler seed 42 ile; dosya başına işlemler dosya adından
  türetilen ayrı bir üreteçle. Aynı betikler aynı sürümlerle her bilgisayarda birebir aynı ses
  dosyalarını üretir (`hazir_veri/kontrol.txt` içindeki sha256 özetleriyle karşılaştırılabilir).

## Nasıl çalıştırılır

Test edilen ortam: Windows 11, Python 3.11, NVIDIA RTX 5060 Laptop GPU (8 GB), CUDA 12.8.

```powershell
# 1) Ortam (RTX 50 serisi için CUDA 12.8'li PyTorch gerekir)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 2) ASVspoof 2019 LA verisini indirip asvspoof/ klasörüne açın:
#    https://datashare.ed.ac.uk/handle/10283/3336  ->  asvspoof/LA/...

# 3) Veri hazırlama (8000 ses, temiz + telefon kopyaları, birkaç dakika)
.venv\Scripts\python.exe veri_hazirla.py --la asvspoof/LA --cikti hazir_veri

# 4) Deneyler
.venv\Scripts\python.exe cnn_egit.py        # ~2 dk     -> cnn_sonuclar.csv
.venv\Scripts\python.exe wav2vec2_egit.py   # ~45 dk    -> wav2vec2_sonuclar.csv
```

Türkçe ön test (ses kayıtları depoda yoktur, bkz. "Veri ve etik"):

```powershell
# XTTS ayrı bir ortamda (bağımlılıkları çakışıyor); ffmpeg gerekir
python -m venv .venv_xtts
.venv_xtts\Scripts\python.exe -m pip install -r requirements_xtts.txt --extra-index-url https://download.pytorch.org/whl/cu128

# kayitlar/k1, k2, k3 klasörlerinde k1_01 ... k1_20 ve k1_referans kayıtları olmalı
.venv_xtts\Scripts\python.exe turkce_sahte_uret.py   # sahte sesleri üretir
.venv\Scripts\python.exe turkce_test.py               # -> turkce_test.csv
```

Norton gibi HTTPS trafiğini tarayan bir antivirüs pip'te SSL hatası verirse komutların sonuna
`--use-feature=truststore` ekleyin.

## Sonuçlar

### ASVspoof 2019 LA (4000 test sesi), EER %

| Deney | Eğitim → Test | CNN | wav2vec2 |
|---|---|---|---|
| A | temiz → temiz | 9,25 | **2,07** |
| B | temiz → telefon | 67,25 | **22,90** |
| C | telefon → telefon | 18,62 | **7,65** |
| ek | telefon → temiz | 22,25 | 5,35 |

Yakalama oranları (`yakalama_FPR1`) `cnn_sonuclar.csv` ve `wav2vec2_sonuclar.csv` dosyalarında.
İki modelde de B, A'dan belirgin biçimde kötü; C, B'den belirgin biçimde iyi. wav2vec2'de telefonla
eğitim, telefon testindeki EER'i %22,90'dan %7,65'e indiriyor.

### Türkçe ön test (3 konuşmacı, 60 gerçek + 60 XTTS v2 sahte ses), EER %

| Eğitim → Test | CNN | wav2vec2 |
|---|---|---|
| temiz → temiz | 50,00 | **14,17** |
| temiz → telefon | 60,83 | 34,17 |
| telefon → telefon | 53,33 | 31,67 |
| telefon → temiz | 15,83 | 33,33 |

Set küçük olduğu için EER'in hata payı yaklaşık ±5–6 puandır; sonuçlar ön test niteliğindedir.
wav2vec2 Türkçe ve görülmemiş bir üretim aracında temiz seste kısmen genelleniyor; telefon hattı
burada da başarıyı düşürüyor, ancak telefonla eğitimin ASVspoof'taki faydası Türkçeye taşınmıyor.
CNN Türkçede şans seviyesinde. Gerçek kayıtlar telefon mikrofonuyla alındı, sahteler doğrudan XTTS
çıktısı; bu kayıt farkı sonuçları etkileyebilir (sessizlik ve ses seviyesi eşitlendi).

Eğitim ayrıntıları (epoch, batch, süre, bellek): `cnn_egitim_notu.txt`, `wav2vec2_egitim_notu.txt`.

## Veri ve etik

- **ASVspoof 2019 LA** verisi bu depoda yoktur; yukarıdaki bağlantıdan, kendi lisans koşullarıyla
  indirilmelidir.
- **Türkçe ses kayıtları** 3 gönüllünün gerçek sesleridir. Kayıtlar ve bunlardan üretilen sahte
  sesler bu depoda yoktur ve hiçbir yerde paylaşılmaz. Gönüllüler sesinin kaydedilmesine, bu
  kayıttan sahte ses üretilmesine ve yalnızca bu deneyde kullanılmasına onay verdi; onaylar yazılı
  rıza formuyla belgelenir ve her an geri alınabilir.
- Sahte sesler yalnızca tespit modelini test etmek için üretildi; kimseyi aramak ya da kandırmak
  için kullanılmaz.
- **XTTS v2** modeli Coqui Public Model License (CPML) altındadır ve yalnızca ticari olmayan
  kullanıma izin verir.
- Eğitilmiş model ağırlıkları (wav2vec2 için model başına ~1,2 GB) depoya eklenmedi.
