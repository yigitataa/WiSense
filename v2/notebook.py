"""Regenerate only the independent V2 notebook. No v1 writes."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def cell(src, kind="code", hidden=False):
    item = dict(cell_type=kind, id=f"v2-{len(cells):02d}", source=src.strip().splitlines(True),
                metadata={"cellView":"form"} if hidden else {})
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    cells.append(item)


def md(title, body):
    cell(f"## {title}\n\n{body}", "markdown")


cell("""# WiSense V2 · Hareket ve konum
**Wi-Fi Based Human Activity Recognition and Indoor Localization Using Deep Learning**

Yeni bir Google Colab oturumu açın. T4 GPU seçip **Tümünü çalıştır** komutunu verin. Kendi Drive bağlantınızı onaylayın. Başka kaynak kod yüklemeniz gerekmez. Çıktı **WiSense_v2_export.zip**.

V1'in sınıf, 2,4 GHz ve boş/tek kişili kayıt seçimi korunur. Eğitim ve test katılımcıları aynıdır. V1 sonuçları daha önce görüldüğü için bu bir takip deneyidir. Bağımsız doğrulama için yeni bir oturum veya katılımcı gerekir.

[WiMANS](https://github.com/huangshk/WiMANS) · [Makale](https://arxiv.org/abs/2402.09430) · [Kaggle](https://www.kaggle.com/datasets/shuokanghuang/wimans)
""", "markdown")
md("1. Kurulum ve kaynaklar", "Colab'ın GPU uyumlu TensorFlow kurulumu kullanılır. Hücreler kodu yalnız geçici /content/wisense_v2_src dizininde oluşturur. Kodlar, hücre menüsünden veya Dosyalar panelinden incelenebilir.")
cell("""%pip -q install "scikit-learn>=1.5" "matplotlib>=3.9" "pandas>=2.2" "keras>=3.12,<4"
from pathlib import Path
import sys, os, json, shutil
os.environ['KERAS_BACKEND'] = 'tensorflow'
SRC = Path('/content/wisense_v2_src')
SRC.mkdir(exist_ok=True, parents=True)
os.chdir(SRC)
sys.path.insert(0, str(SRC))
for package in ('ml','v2'):
    Path(package).mkdir(exist_ok=True)
""")
sources = ["ml/__init__.py","ml/preprocess.py","ml/download.py","ml/evaluate.py",
           "v2/__init__.py","v2/features.py","v2/data.py","v2/models.py","v2/train.py",
           "v2/predict.py","v2/report.py","v2/v1_reference.csv"]
for name in sources:
    text = (root/name).read_text()
    cell(f'#@title {name}\nPath("{name}").write_text({text!r}, encoding="utf8")', hidden=True)
md("2. GPU ve sürüm kontrolü", "GPU görünmüyorsa çalışma zamanı türünü değiştirin. GPU olmadan eğitim başlamaz.")
cell("""import tensorflow as tf, keras, numpy as np, pandas as pd
from IPython.display import display, Image
from ml.preprocess import LABELS, SEED, inspect_csv, select, split, write_json
from ml.download import metadata
from v2.features import VERSION, INPUTS, BINS
from v2.data import make_cache, load_cache, datasets, demo
from v2.models import NAMES
from v2.train import pilot, train, BATCH, WEIGHTS, PATIENCE
from v2.report import evaluate, figures, export
gpus = tf.config.list_physical_devices('GPU')
print('TensorFlow',tf.__version__,'Keras',keras.__version__,gpus)
assert gpus, 'Colab GPU seçin'
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        print('GPU zaten başlatılmış')
keras.utils.set_random_seed(SEED)""")
md("3. Drive ve deney dizini", "V1 dosyaları yalnız okunur. Aynı RUN ile yeniden çalıştırmak, son tamamlanmış epoch'tan devam eder. Yeni deney için RUN adını değiştirin. Checkpoint ve eğitim geçmişleri Drive'da tutulur.")
cell("""from google.colab import drive, files
drive.mount('/content/drive')
BASE = Path('/content/drive/MyDrive/WiSense')
V2 = BASE/'classroom24-v2'
RUN = 'run-01'
assert Path(RUN).name == RUN and RUN not in ('', '.', '..')
ROOT = V2/RUN/'artifacts'
ROOT.mkdir(parents=True,exist_ok=True)
CACHE = V2/(VERSION+'.npz')
print(ROOT)""")
md("4. WiMANS etiketleri ve önbellek", """Eski log-genlik önbelleğinden anten enerjisi tam olarak geri kazanılamaz. V2, Drive'da mevcut olan orijinal NPY dosyalarını tekrar kullanır. Kaggle erişimi sorunluysa **WiSense_v2_data.zip** dosyasını MyDrive/WiSense dizinine koyup bu bölümden devam edin. Yedek, aynı 693 kaydın etiketi ve ölçeklenmemiş V2 özellikleridir.""")
cell("""from zipfile import ZipFile
backup = next((p for p in [BASE/'WiSense_v2_data.zip', V2/'WiSense_v2_data.zip',
                            Path('/content/WiSense_v2_data.zip')] if p.is_file()), None)
csv_path = V2/'annotation.csv'
if backup:
    with ZipFile(backup) as z:
        for dest in [csv_path, CACHE]:
            if not dest.exists():
                temp = dest.with_suffix('.partial')
                with z.open(dest.name) as src, temp.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                temp.replace(dest)
if not csv_path.exists():
    if (BASE/'annotation.csv').exists():
        shutil.copyfile(BASE/'annotation.csv', csv_path)
    else:
        csv_path = metadata(V2)
print(csv_path, 'V2 önbelleği:', CACHE.exists())""")
md("5. Veri dağılımı ve otomatik indirme", "Önce altı ortam-bant çiftini inceleyin. Otomatik indirme hücresi yalnız eksik genlik kayıtlarını getirir. Ham NPY dosyaları yoksa yaklaşık 2 GB gerekir. Video ve MAT indirilmez.")
cell("""frame, counts = inspect_csv(csv_path)
selected = select(frame)
assert len(selected)==693 and selected.presence.sum()==594
counts.to_csv(ROOT/'distribution.csv')
display(selected.head())
print('Kişi var, aktivite Nothing:', selected.activity.eq('Nothing').sum())
print('Boş oda:', selected.presence.eq(0).sum())""")
cell("""#@title Otomatik indirme ve V2 özelliklerinin çıkarılması
if CACHE.exists():
    print('Önbellek bulundu. İndirme atlandı.')
else:
    make_cache(selected, V2/'raw', CACHE, previous=BASE/'raw')
features, stats = load_cache(selected, CACHE)
stats.to_csv(ROOT/'signals.csv', index=False)
display(stats.describe())
print({k:a.shape for k,a in features.items()})""")
md("6. Hareket ve konum özellikleri", """Paket başına ilk anten eksenindeki kareler toplamının karekökü alınır. Kalan 90 değerin paket ortalamasına bölünmesi ortak kazanç değişimini sınırlar. Kayıt 150 zaman dilimine ayrılır. Zaman damgası olmadığı için 20 ms yaklaşık bir süredir.

- Hareket kolu, 1–20 dilim gecikmeli değişimlere ve kaydın başı ile sonuna olan uzaklıklara bakar.
- Ritim kolu, değişim yüzdelikleri, zaman gecikmeleri ve spektral güç oranlarını işler.
- Konum kolu, anten yollarının korelasyonunu ve alt taşıyıcılar arasındaki göreli değişimi kullanır.
- Sabit kanal profili yalnız varlık tahminine verilir. Grafik için ayrılan üç CSI kanalı modele girmez.""")
cell("""assert features['motion'].shape == (693,150,17)
assert features['spatial'].shape == (693,65)
assert features['rhythm'].shape == (693,48)
assert features['profile'].shape == (693,30)
print('Girdi boyutu (MiB):', round(sum(features[k].nbytes for k in INPUTS)/2**20,2))
print('Tüm sinyaller sonlu:', all(np.isfinite(a).all() for a in features.values()))""")
md("7. Aynı gruplar ve yalnız eğitimden normalizasyon", "3, 4, 5, 6 eğitimde, 2 doğrulamada ve 1 testtedir. Boş kayıtlar tek serinin ardışık bloklarıdır. Test sonuçları bağımsız boş oturum başarısını kanıtlamaz. Konum ve aktivite kayıplarının boş kayıtlardaki ağırlıkları sıfırdır.")
cell("""parts = split(selected)
cross = pd.crosstab(parts.split, parts.presence)
display(cross)
assert cross.loc[['train','validation','test'],[0,1]].values.tolist()==[[63,396],[18,99],[18,99]]
for part, users in [('train',[3,4,5,6]),('validation',[2]),('test',[1])]:
    assert sorted(parts.loc[parts.split.eq(part),'subject'].dropna().unique())==users
reference = BASE/'classroom24-v1/artifacts/splits.csv'
if reference.is_file():
    old = pd.read_csv(reference).set_index('id').sort_index()
    current = parts.set_index('id').sort_index()
    for field in ('split','group','presence','activity','location'):
        assert old[field].fillna('-').tolist()==current[field].fillna('-').tolist() and old.index.equals(current.index)
    print('V1 ve V2 örnek kimlikleri, etiketler ve bölümler eşleşti.')
settings = dict(features=VERSION,seed=SEED,epochs=30,batch=BATCH,patience=PATIENCE,weights=WEIGHTS,
                models=list(NAMES),optimizer='AdamW',initial_lr=.0015)
settings_path = ROOT/'experiment.json'
if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
    raise ValueError('Deney ayarları farklı. Yeni RUN adı seçin.')
write_json(settings_path,settings)
data = datasets(parts, features, ROOT)
for _,targets,weights in data.values():
    for k in ('activity','location'):
        np.testing.assert_array_equal(weights[k], targets['presence'].ravel())
# Keşif grafiği yalnız eğitim kayıtlarındandır.
train_rows = parts.split.eq('train') & parts.presence.eq(1)
change = np.exp(features['rhythm'][:,11])-1e-4
display(parts.loc[train_rows].assign(change=change[train_rows]).groupby('activity').change.median())""")
md("8. Conv1D ve küçük pilot", "48 eğitim ve 24 doğrulama örneğiyle bir epoch deneme yapılır. Pilot ağırlıkları tam eğitime taşınmaz. AdamW, kosinüs öğrenme oranı, 16 örneklik batch ve en çok 30 epoch kullanılır. Ağ seçimi doğrulama kümesinde görev başına doğruluk ve makro F1 ortalamasına dayanır. Epoch puanında ağırlıklar konum %45, aktivite %45 ve varlık %10'dur. Dokuz epoch iyileşme olmazsa eğitim durur.")
cell("""tiny = pilot(data)
pilot_log = train(NAMES[0], tiny, ROOT.parent/'pilot', epochs=1)
assert len(pilot_log)==1 and np.isfinite(pilot_log[0]['val_quality'])
print('Pilot başarılı')""")
cell("cnn_history = train(NAMES[0], data, ROOT)")
md("9. LSTM", "İki yönde işlenen zaman dizisi ve ritim özeti kullanılır. Tahmin, üç saniyelik kayıt tamamlandığında üretilir.")
cell("lstm_history = train(NAMES[1], data, ROOT)")
md("10. CNN-LSTM-Attention", "Evrişim ve havuzlamadan sonra çift yönlü LSTM ve iki başlı öz dikkat uygulanır.")
cell("attention_history = train(NAMES[2], data, ROOT)")
md("11. Doğrulama ile seçim ve test", """Her ağ için en iyi doğrulama epoch'u yüklenir. Her görev için üç ağın çıktıları ve bunların eşit ağırlıklı ortalaması arasından doğrulama puanı en yüksek olan seçilir. Eşitlikte ortalama kullanılır. Seçilen çıkışlar tek bir best.keras dosyasında birleştirilir. Ardından test kümesi değerlendirilir.

V1 referansı önceki Colab çalışmasının kaydedilmiş ölçümleridir. delta_pp, doğruluk farkını yüzde puan olarak gösterir. Eksi değerler gerileme anlamına gelir. İlk üç satır V1'in seçilmiş LSTM modeliyle V2'nin seçilmiş birleşik modelini karşılaştırır.""")
cell("""results = evaluate(data, ROOT, SRC/'v2/v1_reference.csv')
display(pd.read_csv(ROOT/'metrics/v1_vs_v2.csv').round(4))""")
md("12. Hata matrisleri ve eğitim grafikleri", "Grafiklerde eğitim ve doğrulama eğrileri, modeller arası farklar, üç görev için hata matrisleri ve örnek CSI sinyalleri yer alır. Matrislerin satırları gerçek sınıfı gösterir.")
cell("""figures(results, ROOT, parts, features)
for p in sorted((ROOT/'figures').glob('*.png')):
    print(p.stem)
    display(Image(filename=str(p),width=720))""")
md("13. V2'yi dışa aktarma", "Modelin yeniden yüklenmesinden sonra 117 kayıttaki üç hata matrisi denetlenir. ZIP'e modeller, demo özellikleri, geçmişler, karşılaştırmalar, grafikler ve yerel tahmin kodu eklenir. V1 sunucusuna otomatik yükleme yapılmaz.")
cell("""demo(parts, features, ROOT)
bundle = export(ROOT, results)
print('Doğrulandı. Bana göndereceğin dosya:', bundle)
files.download(str(bundle))""")
notebook = dict(nbformat=4,nbformat_minor=5,cells=cells,
                metadata=dict(accelerator="GPU", colab={"gpuType":"T4"},
                              kernelspec=dict(name="python3",display_name="Python 3")))
(root/"notebooks/WiSense_Training_v2.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
