"""Build the self-contained V3 Colab notebook."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
cells=[]

def add(text,kind='code'):
    cell=dict(cell_type=kind,id=f'v3-{len(cells):02d}',source=text.strip().splitlines(True),metadata={})
    if kind=='code': cell.update(outputs=[],execution_count=None)
    cells.append(cell)

def md(text): add(text,'markdown')

md('''# WiSense V3 · Hybrid Transfer Learning
WiMANS çift bant (2,4 ve 5 GHz) + kompleks CSI + UT-HAR transfer öğrenme + sınıf bazlı ensemble.

Google Colab'da T4 GPU seçin ve tüm hücreleri çalıştırın. Drive bağlantısını onaylayın. Dosyalar otomatik indirilir. Model eğitimi Google Colab'da gerçekleşir. Son hücre **WiSense_v3_export.zip** üretir. Önceki V1/V2 test kişisi daha önce görülmüş sonuçlardan seçildiği için bu bir takip deneyidir; bağımsız yeni kişi değerlendirmesi ayrıca gerekir.

[WiMANS](https://github.com/huangshk/WiMANS) · [SenseFi UT-HAR](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark) · [UT-HAR arşivi](https://drive.google.com/file/d/1fEiI3nAoOsddR5qcJQXqz4ocM3aMAcwz/view)''')
md('## 1. Kurulum')
add('''%pip -q install gdown scipy "keras>=3.12,<4" "scikit-learn>=1.5" "matplotlib>=3.9" "pandas>=2.2"
import os,sys,json,shutil
from pathlib import Path
os.environ['KERAS_BACKEND']='tensorflow'
SRC=Path('/content/wisense_v3_src'); SRC.mkdir(exist_ok=True)
os.chdir(SRC); sys.path.insert(0,str(SRC))
for p in ('ml','v2','v3','v2/results'): Path(p).mkdir(parents=True,exist_ok=True)''')
for name in ['ml/__init__.py','ml/preprocess.py','ml/download.py','ml/evaluate.py','v2/__init__.py','v2/features.py','v2/models.py','v2/train.py','v2/predict.py','v2/report.py','v2/results/v1_vs_v2.csv','v3/__init__.py','v3/features.py','v3/data.py','v3/models.py','v3/train.py','v3/report.py','v3/predict.py']:
    add(f'#@title {name}\nPath({name!r}).write_text({(ROOT/name).read_text()!r},encoding="utf8")')
    cells[-1]['metadata']['cellView']='form'
md('## 2. GPU kontrolü')
add('''import tensorflow as tf, keras, numpy as np, pandas as pd
from IPython.display import display, Image
from ml.preprocess import write_json, LABELS
from v3.features import INPUTS, VERSION
from v3.data import records,features,ut_data,prepare
from v3.models import NAMES
from v3.train import pretrain,train
from v3.report import finish
from v2.train import pilot
gpus=tf.config.list_physical_devices('GPU'); print(tf.__version__,keras.__version__,gpus)
assert gpus, 'T4 GPU seçin.'
for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
keras.utils.set_random_seed(42)''')
md('## 3. Drive ve ayarlar\nAynı RUN ile yeniden çalıştırırsanız önbellekler ve epoch checkpointleri kullanılır. Değişen deney ayarları için yeni RUN adı seçin.')
add('''from google.colab import drive,files
drive.mount('/content/drive')
BASE=Path('/content/drive/MyDrive/WiSense/classroom-dual-v3')
BASE.mkdir(parents=True,exist_ok=True)
RUN='run-01'
ROOT=BASE/RUN/'artifacts'; ROOT.mkdir(parents=True,exist_ok=True)
CACHE=BASE/'cache'; CACHE.mkdir(exist_ok=True)
UT=BASE/'UT_HAR'; UT.mkdir(exist_ok=True)
EPOCHS=30; UT_EPOCHS=15
settings=dict(version=VERSION,epochs=EPOCHS,ut_epochs=UT_EPOCHS,seed=42,models=list(NAMES),bands=['2.4','5'])
if (ROOT/'experiment.json').exists(): assert json.loads((ROOT/'experiment.json').read_text())==settings, 'Yeni RUN adı seçin.'
write_json(ROOT/'experiment.json',settings)
print('Drive boş alan GB:',shutil.disk_usage(BASE).free/1e9)
print('Çıktı:',ROOT)''')
md('## 4. UT-HAR ve WiMANS etiketlerini yükle\nUT-HAR arşivinin otomatik erişimi kota nedeniyle başarısız olursa kaynak ZIP dosyasını Drive içindeki WiSense/classroom-dual-v3/UT_HAR klasörüne yükleyin. Aynı hücreyi yeniden çalıştırın. Yalnız kaynak eğitim bölümü ön eğitimde kullanılacaktır.')
add('''frame,counts=records(CACHE)
counts.to_csv(ROOT/'distribution.csv')
ut=ut_data(UT,CACHE)
print('UT kaynak eğitim:',[x.shape for x in ut])''')
md('## 5. Veri analizi\n1386 kayıt, 1188 tek kişili ve 198 boş. Nothing insan varlığını gösteren bir aktivitedir. İki bant ayrı kayıt olarak tutulur.')
add('''display(pd.crosstab([frame.wifi_band,frame.split],frame.presence))
display(pd.crosstab(frame.activity,frame.wifi_band))
display(pd.crosstab(frame.location,frame.wifi_band))
assert frame.presence.sum()==1188 and len(frame)==1386''')
md('## 6. Kompleks CSI ön işleme\nHer MAT dosyası tek tek okunur. Antenler arası konjuge çarpım ortak faz hatalarını azaltır. Düşük enerji maskelenir. Zaman damgasına göre 150 dilim, durağan profil, hareket ve ritim hesaplanır. Ham MAT Drive’da birikmez. Bu hücre internet hızına bağlı olarak uzun sürebilir.')
add('''# Önce birkaç gerçek kayıtla indirici ve faz dönüşümünü denetle.
pilot_frame=frame[frame.split.eq('train')].groupby('wifi_band').head(2)
quick=features(pilot_frame,CACHE)
print({k:v.shape for k,v in quick.items()})
f=features(frame,CACHE)
print({k:v.shape for k,v in f.items()})''')
md('## 7. Kişi bazlı veri ayrımı ve normalizasyon\nV2 ile eşleşen kişiler iki bantta da korunur. Boş oda bölümleri aynı seri içindeki bloklardan gelir. Boş kayıtlarda aktivite ve konum kaybı maskelenir. Normalizasyon yalnız WiMANS eğitim örneklerinden öğrenilir. UT-HAR eğitimindeki hareket özellikleri de aynı normalizasyona dönüştürülür.')
add('''data,params=prepare(frame,f,ROOT)
shapes={k:v.shape[1:] for k,v in data['train'][0].items()}
assert [len(data[s][1]['presence']) for s in ('train','validation','test')]==[918,234,234]
print(shapes)''')
md('## 8. Conv1D ve pilot')
add('''pilot_history=train('Conv1D',pilot(data),ROOT.parent/'pilot',epochs=1)
assert len(pilot_history)==1
train('Conv1D',data,ROOT,epochs=EPOCHS)''')
md('## 9. LSTM')
add("train('LSTM',data,ROOT,epochs=EPOCHS)")
md('## 10. CNN-LSTM-Attention, UT-HAR transfer ve faz ablation\nUT-HAR yedi sınıfta ön eğitim. Ortak hareket kodlayıcısı WiMANS dokuz sınıflı modele aktarılır ve ince ayar yapılır. UT-HAR doğrulama/test dosyaları kullanılmaz. Amplitude-Only aynı Conv1D tasarımıyla faz girdisi sıfırlanan kontrol deneyidir.')
add('''train('CNN-LSTM-Attention',data,ROOT,epochs=EPOCHS)
source=pretrain(ut,params,shapes,ROOT,epochs=UT_EPOCHS)
train('UT-Transfer',data,ROOT,epochs=EPOCHS,pretrained=source)
train('Amplitude-Only',data,ROOT,epochs=EPOCHS)''')
md('## 11. Doğrulama bazlı ensemble ve test\nHer görev için tek model, eşit ortalama ve sınıf bazlı ağırlıklı birleşim doğrulamada karşılaştırılır. Sınıf ağırlıkları doğrulama negatif log likelihood ve düzenlileştirme ile öğrenilir. Seçilen ağırlıklar sabitlenir, ardından test ölçümleri ayrı ayrı her bantta ve toplamda alınır. Önceki V1/V2 ile yalnız 2,4 GHz test sonuçları karşılaştırılır.')
add('''result,bundle=finish(frame,f,data,params,ROOT)
display(pd.read_csv(ROOT/'metrics/comparison.csv').round(4))
display(pd.read_csv(ROOT/'metrics/v1_v2_v3.csv').round(4))
print(json.dumps(result['deployment']['selection'],indent=2))''')
md('## 12. Grafikler ve gerçek tahminler')
add('''for path in sorted((ROOT/'figures').glob('*.png')):
    print(path.name); display(Image(filename=str(path),width=800))''')
md('## 13. ZIP dışa aktarma\nPaket modeli, normalizasyonu, test kayıtlarının özelliklerini, gerçek ölçümleri, karşılaştırmaları ve yerel tahmin adaptörünü içerir. Model yeniden yüklenerek tahminler ve hata matrisleri doğrulanır.')
add('''print(bundle, 'MB:',bundle.stat().st_size/1e6)
files.download(str(bundle))''')
notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',colab={'gpuType':'T4'},kernelspec=dict(name='python3',display_name='Python 3')))
(ROOT/'notebooks/WiSense_Training_v3.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
