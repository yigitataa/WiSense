# WiSense V2 | İkinci Colab deneyi

1. [WiSense_Training_v2.ipynb](../notebooks/WiSense_Training_v2.ipynb) dosyasını yeni bir Colab oturumunda açın. T4 GPU seçin, tüm hücreleri çalıştırın ve Drive erişimini onaylayın.
2. Notebook, MyDrive/WiSense/raw altındaki NPY'leri salt okunur kullanır. Eksik dosyalar Kaggle'dan yeni V2 klasörüne indirilir. Daha hızlı başlamak için isteğe bağlı WiSense_v2_data.zip yedeğini açmadan MyDrive/WiSense içine yükleyin. Bu yedek önceki WiSense_data.zip ile aynı özellikleri içermez. Kaggle bağlantısı kesilirse yedeği yükledikten sonra 4. bölümden devam edin.
3. Çalışma zamanı kesilirse aynı RUN adıyla baştan çalıştırın. Son tamamlanan epoch ve optimizer durumu yüklenir. Karıştırma sırası değişebilir. Yöntemi değiştiriyorsanız yeni bir RUN adı seçin.
4. Son hücrede indirilen **WiSense_v2_export.zip** dosyasını paylaşın. Drive kopyası MyDrive/WiSense/classroom24-v2/run-01/WiSense_v2_export.zip yolundadır.

V1'in sunucusu, modeli, çalışma klasörü ve ZIP'i korunur. Yeni model dört giriş kullanır. V2 çıktısını V1 içe aktarma komutuna vermeyin. Yeni paketteki v2/features.py ve v2/predict.py dosyaları yeni giriş sözleşmesini uygular. Eğitim sonuçları doğrulandıktan sonra ayrı bir V2 çalışma dizininden entegrasyon yapılabilir.

## Deney tasarımı

- V1 ile aynı 693 sınıf kaydı, 2,4 GHz ve 459/117/117 ayrımı. Bir kişi yalnızca tek bölümde bulunur. Tek boş oda serisinde blok ayrımı sürer.
- Paket başına anten enerjisinin göreli profili, 150 zaman dilimi, çoklu gecikme ve frekans bantları kullanılır. Aktivite için hareket ve ritim, konum için anten ve alt taşıyıcı değişimi, varlık için kanal profili ve hareket özeti işlenir. LSTM'nin konum kolu ritim özetini de alır.
- Eğitim verisinde 100 ms gecikmeli yumuşatılmış RMS değişiminin kayıt başına medyanları, hareketsiz kişiler için yaklaşık 0,0049 ve yürüyüş için 0,0472'dir. Bu fark bir özellik gözlemidir. Başarı oranı sayılmaz.
- Eğitimde boş örneklerin konum ve aktivite ağırlıkları sıfırdır. Hareket, ritim ve konum normalizasyonu yalnız eğitimdeki tek kişili örneklerden, profil normalizasyonu tüm eğitim kayıtlarından elde edilir. Girdi olarak kayıt kimliği, paket sayısı, kişi kimliği ve etiketler kullanılmaz.
- V1'deki 144–164 bin parametreli ağlar yerine üç daha küçük Keras ağı denenir. Conv1D 34.471, çift yönlü LSTM 26.291, CNN-LSTM-Attention 37.095 parametre içerir. GaussianNoise ve Dropout yalnız eğitim sırasında etkindir.
- Epoch seçimi doğrulama doğruluğu ve makro F1 ortalamasına dayanır. Görev ağırlıkları %45 konum, %45 aktivite ve %10 varlıktır. Görev başına üç tekil ağ ve eşit ağırlıklı olasılık ortalaması doğrulamada karşılaştırılır. Birleştirilmiş model ayrı bir best.keras dosyasında saklanır.
- metrics/v1_vs_v2.csv içinde ilk üç satır önceki LSTM ile yeni birleşik modeli, diğer satırlar aynı adlı mimarileri karşılaştırır. delta_pp doğruluk farkını, f1_delta_pp makro F1 farkını yüzde puan cinsinden verir. Konum ve aktivite 99 tek kişilik kayıtta, varlık tüm 117 kayıtta ölçülür.
- Bu deneyde daha önce raporlanan test kümesi tekrar kullanılıyor. Sonuçları aynı veri ayrımındaki karşılaştırma olarak sunun. Yeni bir katılımcı veya ayrı kayıt oturumu üzerinde bağımsız doğrulama ayrıca gerekir.

## Geliştirme

Proje kökünde `.venv/bin/python -m v2.notebook` ile yalnız yeni notebook üretilir. `.venv/bin/python -m v2.data` yerel ham kayıtlarla küçük yedek paketi hazırlar. `.venv/bin/python -m unittest v2.test_notebook -v` notebook'un iki veri yolunu, maske ve normalizasyonu, Keras girişlerini ve kayıt/yükleme uyumunu geçici dizinlerde sınar. Yerelde model eğitimi yapılmaz.
