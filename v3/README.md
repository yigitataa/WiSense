# WiSense V3

[WiSense_Training_v3.ipynb](../notebooks/WiSense_Training_v3.ipynb) dosyasını Colab'a yükleyin. T4 GPU seçin ve tüm hücreleri çalıştırın. Drive erişimini onaylayın. Eğitim bitince **WiSense_v3_export.zip** dosyasını paylaşın. Drive kopyası MyDrive/WiSense/classroom-dual-v3/run-01/WiSense_v3_export.zip yolundadır. Kesilirse aynı RUN ile yeniden başlayın. Kodlar notebook içinde bulunur.

- İki bantta 1.386 sınıf kaydı. Katılımcı 3–6 eğitim, 2 doğrulama, 1 test. Boş kayıtlar seri içi bloklardır. Test kişisi önceki deneylerden bilindiğinden bu takip deneyi bağımsız dış doğrulama sayılmaz.
- Kompleks MAT dosyaları Kaggle API üzerinden tek tek indirilir ve genlik, faz, zaman özellikleri birlikte üretilir. Ham kopyalar Drive'a kaydedilmez. Özellik önbelleği Drive'da kayıt bazında saklanır.
- [SenseFi UT_HAR.zip](https://drive.google.com/file/d/1fEiI3nAoOsddR5qcJQXqz4ocM3aMAcwz/view) otomatik indirilir. Kota veya erişim hatasında arşivi MyDrive/WiSense/classroom-dual-v3/UT_HAR dizinine koyup ilgili hücreyi tekrar çalıştırın. Yalnız kaynak eğitim pencereleri kullanılır, UT test skoru hesaplanmaz. İki kaynağın ortak hareket kodlayıcısında transfer öğrenme yapılır.
- Üç Keras ailesi, UT-HAR transfer uzmanı ve fazsız kontrol eğitilir. Doğrulama örneklerinde sınıf bazında düzenlileştirilmiş ağırlıklar öğrenilir. Her görev için tek ağ, eşit ortalama ve sınıf bazlı ensemble arasından doğrulama skoruyla seçim yapılır. Test sonuçları seçimde kullanılmaz. Aynı doğrulama kişisinin erken durdurma ve ensemble için kullanılması tahmin edilen doğrulama performansını iyimser kılabilir.
- ZIP, gerçek test özelliklerini, seçilen Keras modelini, tüm model ölçümlerini, doğrulama ağırlıklarını, bant bazında sonuçları, V1/V2 ile eşleşen 2,4 GHz karşılaştırmasını, eğitim grafiklerini ve yerel `v3.predict.Predictor` adaptörünü içerir. Yerel kurulum için proje kökünde `.venv/bin/python -m scripts.import_v3 "$HOME/Downloads/WiSense_v3_export.zip"` çalıştırın. `./start-v3.command` ile 8003 portunda açın. Performans ekranındaki bant düğmeleri hem tabloyu hem matrisi günceller.

Notebook yeniden üretimi `python -m v3.notebook`.
