# Diyabetik Ayak Yarası Segmentasyonu ve Doku Analizi

Telefonla çekilen ayak fotoğrafında diyabetik yarayı bulan, alanını piksel olarak ölçen ve içindeki dokuyu **granülasyon**, **slough** veya **nekroz** olarak sınıflandıran bir sistem. İki U-Net modeli, bir FastAPI sunucusu ve bir React Native uygulamasından oluşur.

> Sayısal Görüntü İşleme dersi projesidir. Teşhis amacıyla kullanılmamalıdır.

## Öne çıkan sonuçlar

| Görev | Ölçüt | Sonuç |
|---|---|---|
| Yarayı bulma (300 test fotoğrafı) | Ortalama Dice | **0,788** |
| Yarayı bulma (300 test fotoğrafı) | Ortalama IoU | **0,686** |
| Baskın dokuyu bulma (105 fotoğraf, çapraz doğrulama) | Doğruluk | **%87,6** |

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Fotoğraf] --> B[Yara modeli<br/>U-Net, ResNet34]
    B --> C[Yara maskesi<br/>kırpma, 256x256]
    C --> D[Doku modeli<br/>U-Net, 3 sınıf]
    D --> E[Alan, baskın doku,<br/>doku yüzdeleri]
```

1. Uygulama fotoğrafı aynı ağdaki sunucuya gönderir.
2. Birinci U-Net yaranın sınırını bulur.
3. İkinci U-Net, yara içindeki her pikseli üç doku türünden birine atar.
4. Uygulama yara sınırını, renkli doku haritasını, baskın dokuyu, yüzdeleri ve alanı gösterir.

Sunucu fotoğrafları yalnızca bellekte işler, diske yazmaz. Projede veritabanı yoktur.

<img src="docs/gorsel/ana_ekran.png" alt="Uygulamanın ana ekranı" width="240">

## Kullanılan teknolojiler

| Katman | Teknolojiler |
|---|---|
| Model | Python, PyTorch, segmentation_models_pytorch, albumentations |
| Görüntü işleme | OpenCV, scikit-image |
| Sunucu | FastAPI, Uvicorn |
| Mobil | React Native, Expo SDK 59, TypeScript |

## Sonuçlar

### Yara segmentasyonu

U-Net, dört klasik yöntemle aynı 300 test fotoğrafında karşılaştırıldı.

| Yöntem | Dice (%95 GA) | Dice medyan | IoU | Kesinlik | Duyarlılık | Yarayı tamamen kaçırdığı | Süre (ms) |
|---|---|---|---|---|---|---|---|
| **U-Net** | **0,788** (0,765–0,810) | **0,870** | **0,686** | **0,774** | 0,859 | 2 | 97 |
| Aktif kontur | 0,272 (0,237–0,309) | 0,104 | 0,206 | 0,348 | 0,332 | 131 | 506 |
| GrabCut | 0,268 (0,233–0,305) | 0,115 | 0,207 | 0,283 | 0,497 | 103 | 260 |
| Otsu + morfoloji | 0,265 (0,232–0,301) | 0,104 | 0,198 | 0,320 | 0,374 | 116 | 12 |
| Otsu | 0,090 (0,076–0,106) | 0,043 | 0,054 | 0,054 | 0,928 | 1 | <1 |

GA: güven aralığı. Süre, Apple M3 üzerinde fotoğraf başına medyandır. Otsu'nun duyarlılığı yüksektir, çünkü görüntünün büyük bölümünü yara sayar.

![Yöntemlerin Dice dağılımı](docs/gorsel/dice.png)

U-Net küçük yaralarda zorlanır. Test fotoğrafları yara alanına göre üç eşit gruba ayrıldığında ortalama Dice küçüklerde 0,704, orta boyda 0,793, büyüklerde 0,868'dir.

![Eğitim kaybı ve doğrulama Dice değeri](docs/gorsel/egitim.png)

### Doku türü

"Baskın doku", yarada en çok pikseli olan dokudur. Çapraz doğrulamada her fotoğraf, aynı ayağı eğitimde görmemiş bir modelle ölçüldü.

| Ölçüm | Fotoğraf | Baskın doku doğruluğu (%95 GA) | Piksel doğruluğu | Dice G / S / N |
|---|---|---|---|---|
| **Yarayı U-Net buluyor (gerçek kullanım)** | 105 | **0,876** (0,800–0,926) | 0,841 | 0,898 / 0,652 / 0,796 |
| Yara bölgesi uzmandan | 106 | 0,849 (0,769–0,905) | 0,821 | 0,880 / 0,683 / 0,735 |
| Karşılaştırma: yalnızca renk | 106 | 0,774 (0,685–0,843) | 0,783 | 0,853 / 0,639 / 0,600 |
| Bağımsız test (WoundTissue) | 13 | 1,000 (0,772–1,000) | 0,953 | 0,973 / 0,804 / 0,959 |

G: granülasyon, S: slough, N: nekroz.

| Baskın doku | Doğru bulunan (gerçek kullanım) |
|---|---|
| Granülasyon | 70 / 74 |
| Nekroz | 8 / 10 |
| Slough | 14 / 21 |

Bu sonuçları okurken:
- Her fotoğrafa "granülasyon" demek yaklaşık %70 doğruluk verir. %87,6 bu düzeyle karşılaştırılmalıdır.
- Bağımsız test küçük ve kolaydır. Yalnızca renge bakan yöntem de 13 fotoğrafın hepsini doğru bilmiştir.
- İlk satır yalnızca U-Net'in yara olarak bulduğu pikselleri, yani etiketli doku piksellerinin %82,7'sini ölçer.
- Doku yüzdeleri ortalama 11,4 puan sapar.

<img src="docs/gorsel/doku_karisiklik.png" alt="Doku modelinin karmaşıklık matrisi" width="420">

Ayrıntılı tablolar: [yara](results/tablo.md), [doku](results/doku_tablo.md).

## Veri

| Veri seti | Kullanım | Fotoğraf |
|---|---|---|
| [DFUC2022](https://www.kaggle.com/datasets/pabodhamallawa/dfuc2022-train-release/data) ([makale](https://arxiv.org/abs/2204.11618)) | Yara segmentasyonu | 2000: 1400 eğitim, 300 doğrulama, 300 test |
| [DFUTissue](https://github.com/uwm-bigdata/DFUTissueSegNet) ([makale](https://arxiv.org/abs/2406.16012)) | Doku türü | 106, 5 katlı çapraz doğrulama |
| [WoundTissue](https://github.com/akabircs/WoundTissue) ([makale](https://arxiv.org/abs/2502.10652), CC BY-NC-SA 4.0) | Bağımsız doku testi | 13 |

Neredeyse aynı olan 39 fotoğraf çifti aynı bölümde tutuldu. Eğitim ayarları test verisine bakılmadan seçildi.

**Veri setleri hasta fotoğrafı içerdiği için bu depoda yer almaz.** Eğitilmiş model ağırlıkları da depoda yoktur. Uygulamayı çalıştırmak için veriyi indirip modelleri eğitmek gerekir.

## Kurulum

Gerekenler: Python 3.14, Node.js 22, telefonda SDK 59 destekleyen Expo Go. Komutlar macOS ve Linux içindir, macOS'ta (Apple M3) denendi.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd mobile && npm install && cd ..
```

Verileri şu klasörlere yerleştir:

```
data/raw/DFUC2022_train_release/DFUC2022_train_images/*.jpg
data/raw/DFUC2022_train_release/DFUC2022_train_masks/*.png
data/tissue/dfutissue/Original/{Images,Annotations}/...
data/tissue/woundtissue/{image,label}/*.png
```

Modelleri eğit ve ölç:

```bash
export PYTHONPATH=ml
.venv/bin/python ml/train.py             # yara modeli, Apple M3'te yaklaşık 2 saat 15 dakika
.venv/bin/python ml/evaluate.py          # results/tablo.md ve grafikler
.venv/bin/python ml/train_tissue.py      # doku modeli
.venv/bin/python ml/evaluate_tissue.py   # results/doku_tablo.md
```

Klasik yöntemlerin ayarları `ml/dfu/classical.py` içinde hazırdır. Aramayı yinelemek için `ml/tune_classical.py` çalıştırılabilir.

## Çalıştırma

İki ayrı terminalde:

```bash
./run_server.sh
```

```bash
cd mobile && npx expo start --port 8083
```

QR kodu telefonla okut. Telefon ve bilgisayar aynı Wi-Fi ağında olmalıdır. Uygulama sunucuyu kendisi bulur. Bulamazsa ana ekrana `http://<bilgisayarın IP adresi>:8000` yaz.

Sunucuda kimlik doğrulama yoktur, yalnızca güvendiğin bir yerel ağda çalıştır.

Testler (veri ve eğitilmiş modeller gerekir):

```bash
.venv/bin/pytest
```

## Proje yapısı

```
ml/
  dfu/                  veri okuma, modeller, klasik yöntemler, ölçütler
  train.py              yara modelinin eğitimi
  train_tissue.py       doku modelinin eğitimi
  evaluate.py           yara sonuçları
  evaluate_tissue.py    doku sonuçları
  tune_classical.py     klasik yöntemlerin ayar araması
  tests/                testler
server/app.py           API: GET /health, POST /segment
mobile/                 Expo uygulaması
results/                sonuç tabloları ve grafikler
```

## Sınırlılıklar

- **Hasta kimliği yok.** Aynı hastanın farklı fotoğrafları eğitim ve teste düşmüş olabilir, bu da sonuçları bir miktar iyimser yapabilir.
- **Test bölümü bu projede ayrıldı.** Sonuçlar DFUC2022 yarışmasının gizli test kümesindeki değerlerle doğrudan karşılaştırılamaz.
- **Nekroz etiketleri uzman çizimi değildir.** 14 fotoğrafta, uzmanların etiketsiz bıraktığı koyu bölgelerden türetildi. Nekroz sonucu olduğundan iyi görünebilir.
- **Slough sınıfı**, DFUTissue'nun fibrin etiketidir ve en zayıf sınıftır.
- **Üç sınıf dışında doku tanınmaz.** Model her yara pikselini bu üç türden birine atar.
- **Alan cm² değil, pikseldir.** Fotoğraflarda ölçek referansı yoktur.
