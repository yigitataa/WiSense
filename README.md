# WiSense

**Wi-Fi Based Human Activity Recognition and Indoor Localization Using Deep Learning**

TensorFlow/Keras ile varlık, bölge ve aktivite sınıflandırması. FastAPI ve React arayüzü WiMANS kayıtlarını oynatır. Telefonun Wi-Fi donanımına erişilmez. Ekrandaki sınıf, A–E bölgelerini gösteren ölçeksiz bir simülasyondur.

## Doğrulanmış Colab deneyi

Bu teslimde üç eğitilmiş ağ, doğrulamada seçilen LSTM, 117 test kaydı, karşılaştırma tablosu ve grafikler bulunur. TensorFlow 2.22.0 ve Keras 3.15.1 ile yerelde üç ağın dokuz hata matrisi Colab ile eşleşti. Varlık sınıflandırması bu testte 117/117 iken LSTM bölge için 26/99, aktivite için 9/99 doğru sonuç verdi. [Sonuçları ve sınırlamaları inceleyin](docs/SUNUM.md).

## Hızlı başlangıç

Bu Mac'teki proje klasöründe `start.command` dosyasını açın. Tarayıcıda [WiSense](http://127.0.0.1:8000) adresini ziyaret edin. Aynı yerel ağa bağlı telefonda Terminal'in yazdığı telefon adresini kullanın. Sunucu tüm ağ arayüzlerini dinler. Güvendiğiniz özel ağda çalıştırın. Durdurmak için sunucu terminalinde Ctrl+C kullanın.

- **Önizleme** modunda kayıtlar gerçek CSI verisidir. İşaretçi ve bilgiler veri setinin etiketleridir. Model skorları gösterilmez.
- **Tahmin** modunda başlangıçta yerel model yüklenir. Varlık skoru 0,5'in altındaysa konum ve aktivite gizlenir. Gerçek etiketler ayrı gösterilir.
- A–E bölgelerine dokunmak o gerçek bölgeden bir test kaydı açar. Oynatıcıda üçer saniyelik bağımsız kayıtlar arasında geçiş, başa sarma ve duraklatma vardır. Kayıtlar sürekli bir yürüyüş rotası oluşturmaz. Tahmin klibin tamamına aittir. Zaman çizgisi kaydın yeniden oynatılmasını gösterir.
- Performans ekranında görevi, ardından tablodan modeli seçin. Henüz eğitim sonucu yoksa sayfa bir durum mesajı gösterir.

### Teslim ZIP dosyasını yeni bilgisayarda açmak

WiSense_final.zip içindeki wisense klasöründe şu komutları çalıştırın. Arayüz derlenmiştir. Gösterim için ham veri, Colab veya Node kurulumu gerekmez. Tam test paketinde ham veri kontrolleri de vardır. Bunlar için temiz kurulumdaki veri hazırlama komutlarını çalıştırın.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## Colab eğitimi

1. [Colab](https://colab.research.google.com/) içinde Dosya → Not defteri yükle ile [WiSense_Training.ipynb](notebooks/WiSense_Training.ipynb) dosyasını açın. T4 GPU seçin. Tümünü çalıştırın ve kendi Drive'ınız için bağlantıyı onaylayın.
2. Notebook Python kaynaklarını içinde taşır. Bölüm 4 etiketi, bölüm 5 dağılım kontrolünün ardından 693 NPY dosyasını indirir. Açık Kaggle API kullanılır. Video, MAT veya hesap anahtarı gerekmez. Drive'da yaklaşık 2,5 GB ayırın. İndirme kesilirse hücreyi yeniden çalıştırın.
3. Kaggle erişimi sorunluysa yereldeki `WiSense_data.zip` dosyasını Drive'da **MyDrive/WiSense/** içine yükleyin ve 4. bölümden devam edin. Yaklaşık 128 MiB olan bu yedek, annotation.csv ile normalizasyon öncesi gerçek sinyal özelliklerini içerir. Eğitim sonuçları bu dosyada bulunmaz.
4. Önce 48 eğitim ve 24 doğrulama kaydıyla tek epoch Conv1D denemesi yapılır. Tam deneyin üç ağı bağımsız başlatılır. Her epoch sonrası model ve optimizer durumu iki dönüşümlü dosyada, günlük JSON olarak Drive'a yazılır. Oturum kesilirse aynı RUN adıyla tümünü tekrar çalıştırın. Son tamamlanan epoch'tan devam eder. Karıştırma ve GPU işlemleri bit düzeyinde aynı seyretmeyebilir. Veriyi, mimariyi veya deney ayarlarını değiştirirken yeni RUN adı seçin.
5. Son hücre **WiSense_export.zip** dosyasını indirir. Tarayıcı indirmezse Drive'daki `MyDrive/WiSense/classroom24-v1/WiSense_export.zip` yolundan alın. Aktarım için bu tek dosya yeterlidir. Paylaşırken veri setinin kullanım koşullarına uyun.

## Yerel modele geçiş

Sunucuyu durdurun. Yalnız kendi Colab çalışmanızdan alınan ZIP'i kullanın.

```bash
cd "/Users/yigitata/Downloads/deep proje/wisense"
.venv/bin/python -m scripts.import_model "$HOME/Downloads/WiSense_export.zip"
./start.command
```

İçe aktarma önce geçici bir dizinde sürümleri, yapılandırmayı, test kimliklerini, etiketleri ve en iyi modelin yerelde tekrar hesaplanan üç hata matrisini kontrol eder. Uyuşmazlıkta eski dosyalar korunur. Başarılı olursa önceki artifacts dizini data/processed/previous-* altına taşınır. Sunucu yeniden başladığında sayfayı yenileyin. Colab ve internet bağlantısı gerekmez. Keras yükleme hatasında ZIP içindeki versions.json ile yerel sürümleri karşılaştırın.

| Çıktı | İçerik |
|---|---|
| artifacts/models/ | Üç en iyi epoch ve seçilen best.keras |
| artifacts/config.json, normalization.npz | Girdi boyutu, etiket haritaları, eşik, tohum, eğitim ortalamaları ve standart sapmalar |
| artifacts/splits.csv, signals.csv, distribution.csv | Bölümler, sinyal istatistikleri, kaynak dağılımı |
| artifacts/metrics/results.json, comparison.csv | Epoch geçmişleri, doğrulama ve test skorları, matrisler, karşılaştırma |
| artifacts/figures/ | Kayıp, doğruluk, hata matrisleri, makro F1 ve CSI grafikleri |
| artifacts/demo/ | 117 normalize edilmemiş özellik dizisi ve index.json |
| artifacts/versions.json | Python, TensorFlow, Keras ve NumPy sürümleri |

## Temiz kurulum

GitHub deposunda kaynak kod, V1 ve V2 notebook'ları ve değerlendirme sonuçları bulunur. Ham CSI kayıtları, demo örnekleri, eğitilmiş Keras modelleri, ZIP paketleri ve yerel bağımlılıklar Git dışında tutulur. Çalışan tahmin demosu için Colab'da eğitim yapıp oluşan V1 export ZIP'ini aşağıdaki kurulumdan sonra içe aktarın. V2 deneyinin sonuçları ve kendi paket biçimi için [V2 dokümantasyonuna](v2/README.md) bakın.

Yerelde Python 3.12 ve Node 22.23 ile doğrulandı. Komutları wisense dizininden çalıştırın. Mevcut sanal ortamı yeniden oluşturmak gerekmez.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
```

Colab ZIP'i varsa doğrudan içe aktarın. Önizleme ve yerel veri analizi için şu komutlar gereklidir. Tam indirme mevcut dosyaları atlar.

```bash
.venv/bin/python -m ml.download --full
.venv/bin/python -m scripts.prepare
.venv/bin/python -m scripts.figures
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Sunucuyu yalnız bilgisayarda kullanmak için host değerini 127.0.0.1 yapın. Arayüz geliştirmesinde ikinci terminalde frontend dizininden `npm run dev` ile Vite başlatılabilir. Vite /api isteklerini 8000 portuna aktarır. Dağıtımda derlenmiş arayüz ve API aynı porttadır. Python kaynakları değiştiğinde notebook'u `.venv/bin/python scripts/notebook.py` ile güncelleyin.

## API

| Yol | Davranış |
|---|---|
| GET /api/health | Yüklenen ağ, ortam, bant, kayıt sayısı |
| GET /api/samples | Oynatma sırası ve gerçek etiketler |
| GET /api/replay/act_1_1 | Sinyal, milisaniye ekseni, gerçek etiket ve varsa model çıktısı |
| POST /api/predict | JSON gövdesi `{"id":"act_1_1"}`. Model yoksa 503, bilinmeyen kayıt için 404 |
| GET /api/metrics | Model seçim bilgileri, görev metrikleri ve geçmişler |

Etkileşimli API belgesi [/docs](http://127.0.0.1:8000/docs) adresindedir. REST ile her istemcinin oynatma konumu bağımsızdır. Model yalnız sinyal özelliklerini alır. Etiketler karşılaştırma için yanıt oluşturulurken eklenir.

## Deney tasarımı

[Sunum notları](docs/SUNUM.md) ve [veri dağılımı](docs/dataset.png) deneyin gerekçelerini içerir. Dersin 09_CNN_config materyalinin 15. sayfasındaki Keras ve sınıflandırma koşulları üç modelde de uygulanmıştır. Öğretim materyalleri proje dışında tutulmuştur.

Kaynaklar · Huang ve arkadaşları, [WiMANS makalesi](https://arxiv.org/abs/2402.09430) · [Resmî depo](https://github.com/huangshk/WiMANS) · [Kaggle](https://www.kaggle.com/datasets/shuokanghuang/wimans).
