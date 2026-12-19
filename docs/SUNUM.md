# WiSense · Sunum akışı

## 1. Araştırma sorusu
Üç saniyelik Wi-Fi CSI genliklerinden, eğitimde görülmeyen bir kişinin varlığını, yaklaşık bölgesini ve aktivitesini sınıflandırabilir miyiz? Deney kapsamı tek bir sınıf, tek bir bant ve en çok bir kişidir. Bir bölge etiketi metre cinsinden konum vermez.

## 2. Veri
[Dağılım grafiği](dataset.png) üzerinden anlatın. 11.286 farklı kayıt kimliği var. 3 ortam × 2 bant için her çiftte 594 tek kişili ve 99 boş kayıt bulunuyor. Sayılar eşit olduğu için ilk çift olan classroom ve 2,4 GHz seçildi. Seçim model başarısına dayanmıyor.

Her aktivitede 66 kayıt var. A bölgesinde 126, diğer bölgelerde 117'şer örnek bulunuyor. Altı kullanıcının dolu etiket sütunları ayrı ayrı kontrol edildi. Nothing durumunda insan var ve bölge biliniyor. Sıfır kişili kayıtta iki yardımcı hedef de tanımsız.

## 3. Sinyal işleme
[CSI örnekleri](../artifacts/figures/csi.png) boş oda, hareketsiz kişi ve yürüyüş kayıtlarını gösterir. 693 NPY dosyasında paket sayısı 2.521–2.990. Diğer eksenler 3 × 3 × 30. Geçersiz değer, negatif genlik ve şekil kontrolünden sonra her paket 270 kanala açıldı. Logaritmik genliğin ortalaması ve standart sapması eşit paket aralıklı 100 dilimde hesaplandı. Her kayıt 100 × 540 oldu. Paket zaman damgaları bulunmadığından 30 ms, ortalama dilim süresidir. Eğitim kümesindeki kanal ortalaması ve standart sapması bütün kümelere uygulandı. Z skorları ±8 aralığına sınırlandı.

## 4. Deney düzeni
| Küme | Katılımcı | Tek kişi | Boş | Toplam | Pay |
|---|---|---:|---:|---:|---:|
| Eğitim | 3, 4, 5, 6 | 396 | 63 | 459 | %66,2 |
| Doğrulama | 2 | 99 | 18 | 117 | %16,9 |
| Test | 1 | 99 | 18 | 117 | %16,9 |

Katılımcı ayrımını korumak için hedef %70/15/15 oranından sapıldı. Tohum 42. Her aktivite eğitimde 44, doğrulama ve testte 11'er defa gözlendi. Boş kayıtlar tek bir seriden geldiği için ilk 63, sonraki 18 ve son 18 kayıt ayrı bloklarda kullanıldı. Boş sınıfındaki oturum bağımlılığı ve tek test katılımcısı genelleme iddialarını sınırlar.

## 5. Üç Keras ağı
- Conv1D, 48 ve 64 filtre ile yerel değişimleri çıkarır ve zaman boyutunda ortalar.
- LSTM, 64 birimle sıralı sinyalin son durumunu kullanır.
- CNN-LSTM-Attention, 48 filtre, batch normalization, havuzlama, 64 birimli LSTM ve zamansal öz dikkat kullanır.

Ortak temsilden sigmoid varlık, 5 sınıflı bölge ve 9 sınıflı aktivite softmax çıktıları üretilir. İkili ve seyrek kategorik çapraz entropi kayıpları toplanır. Boş örneğin konum ve aktivite ağırlığı sıfırdır. Eğitimde varlık kaybı sınıf frekansına ters ağırlıklandırılır. Adam öğrenme oranı 0,001, batch 16, üst sınır 30 epoch ve erken durdurma sabrı 6 epoch.

## 6. Eğitim ve test sonuçları

Her modelin doğrulama kaybının en düşük olduğu epoch seçildi. Üç görevin ortalama doğrulama makro F1 değeri LSTM'de %42,51, Conv1D'de %37,76 ve CNN-LSTM-Attention'da %37,69 oldu. Bu kurala göre yerel uygulamada LSTM'nin 6. epoch ağırlıkları kullanılıyor.

| Model | Seçilen / toplam epoch | Varlık doğruluğu | Bölge doğruluğu | Bölge makro F1 | Aktivite doğruluğu | Aktivite makro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Conv1D | 1 / 7 | %100 | %27,27 | %16,86 | %14,14 | %10,14 |
| LSTM | 6 / 12 | %100 | %26,26 | %19,91 | %9,09 | %4,91 |
| CNN-LSTM-Attention | 1 / 7 | %100 | %19,19 | %14,56 | %18,18 | %12,51 |

Üç ağ da 18 boş ve 99 tek kişilik kaydı doğru ayırdı. Varlık makro F1 değerleri %100. Ortak boş oda serisi nedeniyle bu sonucun başka gün veya mekânlarda tekrarlanacağı söylenemez.

**Bölge tahmini** için LSTM 99 örneğin 26'sını doğru sınıflandırdı. Eğitimde en sık görülen bölgelerden A'yı sürekli seçmek testte 27 doğru verir. LSTM hiç D tahmini üretmedi. Seçilen epoch'ta eğitim doğruluğu %70,71 iken doğrulama %25,25 idi. Bu fark, kişinin değiştiği durumda genellemenin zayıf olduğuna işaret ediyor.

**Aktivite tahmini** için her sınıftan 11 test kaydı var. Tek sınıfa sabit tahmin %11,11 doğruluk verir. LSTM 9 doğru tahmin üretti ve 99 kaydın 48'ini dönme olarak etiketledi. Testte en yüksek aktivite doğruluğunu 18 doğru ile CNN-LSTM-Attention aldı. Bu karşılaştırma, doğrulama kümesinde yapılan seçimi değiştirmedi.

Bölge ve aktivite skorları gerçek tek kişili kayıtlardaki ham çıkışlara aittir. Hata matrislerinde satırlar gerçek sınıfları, sütunlar tahminleri gösterir. Model skorları kalibre edilmiş güven garantileri değildir.

[Karşılaştırma grafiği](../artifacts/figures/comparison.png) · [Tüm metrikler](../artifacts/metrics/comparison.csv) · [LSTM doğruluk eğrileri](../artifacts/figures/LSTM-accuracy.png) · [LSTM aktivite matrisi](../artifacts/figures/LSTM-activity.png)

## 7. Canlı gösterim
İlk kayıtta (act_1_1) A bölgesinde hareketsiz bir kişi var. Ağ varlığı doğru saptıyor, ancak E bölgesi ve dönme tahmini yapıyor. İkinci kayıtta (act_201_82) oda boş. İnsan işaretçisi kayboluyor ve iki yardımcı tahmin gizleniyor. Üçüncü kayıtta (act_1_2) gerçek aktivite yürüyüş. Performans sekmesinde önce varlık, sonra aktivite matrisini açın ve farkı gösterin.

Yeni deneyler için altı katılımcıda dönüşümlü dışarıda bırakma, ayrı boş oturumlar ve ortamlar arası aktarım değerlendirilebilir. Çok kişili senaryoda tek softmax yeterli olmayacağından kullanıcı başına veya çok etiketli bir çıkış tasarımı gerekir.

Huang ve arkadaşları · [WiMANS](https://arxiv.org/abs/2402.09430) · [Veri](https://www.kaggle.com/datasets/shuokanghuang/wimans) · [Resmî kod](https://github.com/huangshk/WiMANS).
