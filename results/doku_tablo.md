# Doku türü sonuçları

| Ölçüm | Fotoğraf | Baskın doku doğru (%95 GA) | Piksel doğruluğu | Dice G / S / N | Yüzde hatası |
|---|---|---|---|---|---|
| Çapraz doğrulama, yara bölgesi verilmiş | 106 | 0.849 (0.769–0.905) | 0.821 | 0.880 / 0.683 / 0.735 | 11.3 puan |
| Çapraz doğrulama, bölgeyi U-Net buluyor | 105 | 0.876 (0.800–0.926) | 0.841 | 0.898 / 0.652 / 0.796 | 11.4 puan |
| Karşılaştırma: yalnız renk, çapraz doğrulama | 106 | 0.774 (0.685–0.843) | 0.783 | 0.853 / 0.639 / 0.600 | 15.3 puan |
| Bağımsız test (WoundTissue) | 13 | 1.000 (0.772–1.000) | 0.953 | 0.973 / 0.804 / 0.959 | 5.6 puan |
| Karşılaştırma: yalnız renk, bağımsız test | 13 | 1.000 (0.772–1.000) | 0.956 | 0.972 / 0.852 / 0.950 | 3.4 puan |

G granülasyon, S slough (fibrin), N nekroz. U-Net, etiketli doku piksellerinin %82.7 kadarını yara olarak bulmuştur.

## Dokuya göre baskın doku (çapraz doğrulama)

| Doku | Baskın olduğu fotoğraf | Yara verilmişken bulunan | U-Net bölgesiyle bulunan |
|---|---|---|---|
| Granülasyon | 72 | 67 | 70/74 |
| Slough (fibrin) | 25 | 16 | 14/21 |
| Nekroz | 9 | 7 | 8/10 |

Her fotoğrafa granülasyon demek, baskın dokuyu %68 oranında doğru bilirdi.

Nekroz etiketleri uzman çizimi değildir: uzmanların yara içinde etiketsiz bıraktığı koyu bölgelerden türetildi ve gözle denetlendi. Ayrıca bu bölgeler koyuluğa göre seçildiği için nekroz sonucu olduğundan iyi görünebilir.
