"""Build a portable notebook with the exact ML source used by the local service."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def cell(text, kind="code", hidden=False):
    item = dict(cell_type=kind, metadata={"cellView": "form"} if hidden else {},
                source=text.strip().splitlines(True), id=f"ws-{len(cells):02d}")
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    cells.append(item)


def section(n, title, text):
    cell(f"## {n}. {title}\n\n{text}", "markdown")


cell("""# WiSense
**Wi-Fi Based Human Activity Recognition and Indoor Localization Using Deep Learning**

Google Colab → Çalışma zamanı türünü değiştir → GPU → Tümünü çalıştır. Drive erişimini onaylayın.
Bu dosya tüm Python modüllerini içerir. Yeni bir oturumda tekrar çalıştırmak aynı RUN klasöründeki son tamamlanmış epoch'tan devam eder. Bağımsız bir deney için RUN adını değiştirin.

[WiMANS makalesi](https://arxiv.org/abs/2402.09430) · [Kaggle](https://www.kaggle.com/datasets/shuokanghuang/wimans) · [Kod](https://github.com/huangshk/WiMANS)
""", "markdown")
section(1, "Kütüphanelerin kurulması", "Colab'ın GPU uyumlu TensorFlow ve Keras 3 kurulumunu kullanır. Gömülü kaynakları sol paneldeki ml dizininde inceleyebilirsiniz.")
cell("""%pip -q install "scikit-learn>=1.5" "matplotlib>=3.9" "pandas>=2.2" \"keras>=3.10,<4\"
from pathlib import Path
import sys, os
os.environ['KERAS_BACKEND']='tensorflow'
os.chdir('/content')
sys.path.insert(0, '/content')
Path('ml').mkdir(exist_ok=True)""")
for path in sorted((root / "ml").glob("*.py")):
    cell(f'#@title ml/{path.name}\nPath("ml/{path.name}").write_text({path.read_text()!r}, encoding="utf8")', hidden=True)
section(2, "GPU kontrolü", "GPU yoksa eğitim başlamaz.")
cell("""import tensorflow as tf, keras, numpy as np, pandas as pd
from ml.preprocess import SEED, CONFIG, inspect_csv, select, split, prepare, datasets, demo
from ml.download import metadata, download
from ml.models import NAMES
from ml.train import train
from ml.evaluate import evaluate, plots, plot_csi, export
print(tf.__version__, keras.__version__, tf.config.list_physical_devices('GPU'))
assert tf.config.list_physical_devices('GPU'), "Colab GPU seçin"
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
keras.utils.set_random_seed(SEED)""")
section(3, "Google Drive bağlantısı", "Kayıtlar MyDrive/WiSense altında tutulur. Başarılı indirmeler tekrar istenmez.")
cell("""from google.colab import drive, files
from zipfile import ZipFile
drive.mount('/content/drive')
BASE = Path('/content/drive/MyDrive/WiSense')
RUN = 'classroom24-v1'
ROOT = BASE / RUN / 'artifacts'
RAW = BASE / 'raw'
CACHE = BASE / 'features-v1.npz'
ROOT.mkdir(parents=True, exist_ok=True)""")
section(4, "WiMANS veri setinin yüklenmesi", "Varsayılan olarak Kaggle açık API ile indirilir. Kaggle erişimi kısıtlıysa WiSense_data.zip dosyasını Drive içinde MyDrive/WiSense klasörüne koyup bu hücreden devam edin. Bu yedek dosya yalnızca aynı açık verinin normalize edilmemiş özelliklerini ve etiketlerini içerir.")
cell("""csv_path = BASE/'annotation.csv'
backup = BASE/'WiSense_data.zip'
if backup.exists() and (not CACHE.exists() or not csv_path.exists()):
    import shutil
    with ZipFile(backup) as z:
        for dst in (csv_path, CACHE):
            with z.open(dst.name) as src, dst.with_suffix('.part').open('wb') as out:
                shutil.copyfileobj(src, out)
            dst.with_suffix('.part').replace(dst)
if not csv_path.exists():
    csv_path = metadata(BASE)
print(pd.read_csv(csv_path, dtype=str).head())""")
section(5, "Keşifsel veri analizi", "Altı ortam-bant çiftinde de 594 tek kişilik ve 99 boş kayıt bulunur. İlk çift seçildi. nothing bir kişiyi ifade eder. empty_room bir ortam adıdır.")
cell("""frame, counts = inspect_csv(csv_path)
selected = select(frame)
assert len(selected) == 693
counts.to_csv(ROOT/'distribution.csv')
display(selected.head())""")
cell('### Otomatik indirme · 693 CSI amplitude NPY\nYalnızca seçilen kayıtlar indirilir. Başarıyla kaydedilen dosyalar atlanır. Boş Drive için yaklaşık 2,5 GB alan ayırın. İndirme yarıda kalırsa bu hücreyi tekrar çalıştırın.', 'markdown')
cell("""if not CACHE.exists():
    download(RAW, selected.id.tolist())
    a = np.load(RAW/'wifi_csi/amp'/f'{selected.id.iloc[0]}.npy')
    print(a.shape, a.dtype, a.min(), a.mean(), a.max())
else:
    print('Hazır özellikler kullanılıyor:', CACHE)""")
section(6, "Veri ön işleme", "Değişken paket sayısı için 100 zaman aralığı, her aralıkta 270 log1p genlik ortalaması ve 270 standart sapma. NPY dosyaları tek tek okunur. Geçersiz veri işlemi durdurur. Önbellek henüz normalize edilmemiştir.")
cell("""if CACHE.exists():
    with np.load(CACHE, allow_pickle=False) as cache:
        assert np.array_equal(cache['ids'], selected.id.to_numpy())
        x = cache['features']
        stats = pd.read_csv(__import__('io').StringIO(str(cache['stats'])))
else:
    x, stats = prepare(RAW, selected)
    np.savez_compressed(BASE/'building.npz', features=x, ids=selected.id.to_numpy(dtype=str), stats=stats.to_csv(index=False))
    (BASE/'building.npz').replace(CACHE)
assert x.shape == (len(selected), CONFIG['bins'], 2*int(np.prod(CONFIG['axes'])))
stats.to_csv(ROOT/'signals.csv',index=False)
print(x.shape, x.nbytes/1e6, 'MB')
display(stats.describe())
plot_csi(x, selected, ROOT/'figures')""")
section(7, "Eğitim, doğrulama ve test ayrımı", "Dört katılımcı eğitimde, birer katılımcı doğrulama ve testte. Tek boş seri ardışık 9 kayıtlık bloklarla 7/2/2 bölünür. Boş sınıfı için bağımsız oturum genellemesi ölçülemez. Ölçek yalnız eğitimden öğrenilir. Boş kayıtların konum ve aktivite ağırlığı sıfırdır.")
cell("""parts = split(selected)
print(pd.crosstab(parts.split, parts.presence), parts.groupby('split').group.unique())
data = datasets(parts, x, ROOT)
demo(parts, x, ROOT)
print('Seed', SEED, 'shape', data['train'][0].shape)""")
section(8, "Conv1D eğitimi", "İlk deneme 48 eğitim ve 24 doğrulama örneğinde bir epoch sürer. Ardından bağımsız tam eğitim başlar. Adam 0.001, batch 16, en fazla 30 epoch, sabır 6. Deneme modeli yarışmaya girmez.")
cell("""rng = np.random.default_rng(SEED)
def small(part, n):
    signals, y, w = data[part]
    idx = rng.choice(len(signals), n, replace=False)
    return signals[idx], {k:v[idx] for k,v in y.items()}, {k:v[idx] for k,v in w.items()}
pilot = dict(train=small('train',48), validation=small('validation',24))
train(NAMES[0], pilot, ROOT.parent/'pilot', epochs=1)
print('Küçük deneme tamamlandı')""")
cell("h1 = train(NAMES[0], data, ROOT)")
section(9, "LSTM eğitimi", "Aynı normalizasyon ve bölümler ile tek katmanlı LSTM.")
cell("h2 = train(NAMES[1], data, ROOT)")
section(10, "CNN-LSTM-Attention eğitimi", "Evrişim, tekrarlayan katman ve zamansal öz dikkat.")
cell("h3 = train(NAMES[2], data, ROOT)")
section(11, "Modellerin değerlendirilmesi", "Her ağın en düşük doğrulama kaybına sahip checkpoint'i kullanılır. Üç görevde ortalama doğrulama makro F1 değeri en yüksek ağ seçilir. Konum ve aktivite değerlendirmesi gerçek tek kişili kayıtlar üzerindedir.")
cell("results = evaluate(data, ROOT, NAMES)")
section(12, "Sonuç grafikleri", "Matrislerde satırlar gerçek etiket, sütunlar tahmin. Precision ve recall makro ortalamadır.")
cell("""from IPython.display import Image, display
plots(results, ROOT)
for p in sorted((ROOT/'figures').glob('*.png')):
    print(p.stem)
    display(Image(filename=str(p), width=760))""")
section(13, "Dışa aktarma", "En iyi modeli yeniden yükler ve tüm test girdilerini doğrular. ZIP Drive'da kalır. Yerel kurulum için README'deki import komutunu çalıştırın.")
cell("""bundle = export(ROOT)
print(bundle)
files.download(str(bundle))""")
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(accelerator="GPU", colab={"gpuType":"T4"}, kernelspec=dict(name="python3",display_name="Python 3")))
(root/"notebooks/WiSense_Training.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
