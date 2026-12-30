# Müşteri Kaybı (Churn) Sınıflandırması
Müşteri Kaybı (Churn) Analizi ve Sınıflandırması

IBM Telco Customer Churn veri seti üzerinde Logistic Regression, Decision Tree ve kNN sınıflandırma modellerinin uçtan uca Python Pipeline yapısı ile karşılaştırılması.

Problem Tanımı

Müşteri kaybı (churn), bir abonenin hizmeti sonlandırmasıdır. Yeni müşteri kazanmak mevcut müşteriyi elde tutmaktan daha maliyetli olduğundan, ayrılma riski taşıyan müşterilerin önceden tespit edilmesi iş açısından kritik öneme sahiptir.

Bu projede amaç, müşteri özelliklerinden hareketle ikili sınıflandırma yaparak abonenin ayrılma (target = 1) veya kalma (target = 0) durumunu tahmin etmek ve farklı algoritmaları yalnızca genel doğrulukla (Accuracy) değil; Precision, Recall, F1 ve ROC-AUC metrikleriyle birlikte değerlendirmektir.

Veri Kaynağı
Veri seti: IBM Telco Customer Churn (açık örnek veri seti; gerçek kişisel veri içermez)
Resmi bağlantı: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
Erişim tarihi: 30 Aralık 2026
Kütüphane dokümantasyonu: scikit-learn (erişim tarihi: 30 Aralık 2026)
Veri yükleme davranışı: churn_analysis.py önce yerel Telco-Customer-Churn.csv dosyasını arar; dosya yoksa yukarıdaki URL üzerinden çevrimiçi olarak okur.
Test seti sınıf dağılımı (1.409 örnek): 1.035 kalan (Churn = 0, %73,46) ve 374 ayrılan (Churn = 1, %26,54).
Kurulum ve Çalıştırma

Sanal makine, Docker veya ücretli bir hizmet gerekmez. Python 3 ile doğrudan çalıştırılabilir:

bash
pip install -r requirements.txt
python churn_analysis.py

Çalıştırma sonucunda tüm metrik tabloları ve grafikler otomatik olarak outputs/ klasörüne kaydedilir.

Proje Yapısı
text
├── churn_analysis.py              # Veri yükleme, ön işleme, eğitim ve çıktı üretimi (3 fonksiyon)
├── requirements.txt               # Gerekli Python paketleri
├── README.md                      # Proje özeti, kurulum, sonuçlar ve sınırlılıklar
├── NOTLAR.md                      # Geliştirme notları (ne denedim, ne yanlış gitti, nasıl düzelttim)
├── .gitignore                     # .env ve geçici dosyaları repo dışında tutar
├── docs/
│   ├── akis_semasi.md             # Metin tabanlı akış şeması
│   └── Müşteri Kaybı Tahmin Akış Şeması.png
└── outputs/
    ├── model_comparison.csv       # Model metrik tablosu (CSV)
    ├── model_comparison.json      # Model metrik tablosu (JSON)
    ├── model_comparison.md        # Model metrik tablosu (Markdown)
    ├── metrics_comparison.png     # Metrik karşılaştırma grafiği
    └── confusion_matrices.png     # Karmaşıklık matrisleri
Model Karşılaştırma Sonuçları

Sonuçlar outputs/model_comparison.csv ve outputs/model_comparison.json dosyalarından alınmıştır (F1 skoruna göre azalan sıralı):

Model	Accuracy	Precision	Recall	F1	ROC_AUC
Logistic Regression	0.8055	0.6572	0.5588	0.6040	0.8419
kNN (n_neighbors=7)	0.7651	0.5556	0.5749	0.5650	0.8052
Decision Tree (max_depth=6)	0.7913	0.6342	0.5053	0.5625	0.8351
En iyi genel model: Logistic Regression (Accuracy, Precision, F1 ve ROC-AUC'de birinci).
En yüksek Recall: kNN (0.5749, TP=215, FN=159); ayrılacak müşterileri en yüksek oranda yakalar ancak yanlış alarm sayısı (FP=172) daha yüksektir.
En düşük Recall: Decision Tree (0.5053, TP=189, FN=185).
Görseller

Metrik Karşılaştırması
Karmaşıklık Matrisleri
Akış Şeması

Sınırlılıklar
Veri seti kapsamı: IBM Telco Customer Churn verisi tek bir telekom senaryosuna aittir; farklı sektörlere veya güncel müşteri davranışlarına doğrudan genellenmeyebilir.
Sınıf dengesizliği ve Recall: Test setinde kayıp (Churn = 1) sınıfı azınlıkta olduğu için (%26,54) modellerin genel doğruluğu (özellikle Logistic Regression'da 0.8055) yüksek görünse de kayıp müşteriyi yakalama (Recall) değerleri 0.5053–0.5749 bandında sınırlı kalmıştır (class_weight veya karar eşiği optimizasyonu uygulanmamıştır).
Optimizasyon ve doğrulama: Modeller temel ayarlarla ve tek bir %80/%20 bölünmesiyle çalıştırılmıştır; kapsamlı hiperparametre araması (GridSearchCV), k-katlı çapraz doğrulama veya ileri topluluk (ensemble) modelleri dahil edilmemiştir.
Güvenlik ve Gizlilik
Depoda API anahtarı, parola veya gerçek kişi verisi bulunmamaktadır.
.env ve sanal ortam klasörleri .gitignore ile sürüm kontrolü dışında tutulmaktadır.
IBM Telco Customer Churn veri seti üzerinde **Logistic Regression**, **Decision Tree** ve **kNN** modellerinin karşılaştırılması.

- Veri kaynağı: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Kurulum ve çalıştırma:

```bash
pip install -r requirements.txt
python churn_analysis.py
```
## Model Karşılaştırma Sonuçları

| Model | Accuracy | Precision | Recall | F1 | ROC_AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8419 |
| kNN | 0.7651 | 0.5556 | 0.5749 | 0.5650 | 0.8049 |
| Decision Tree | 0.7913 | 0.6342 | 0.5053 | 0.5625 | 0.8351 |

## Görseller
![Metrik Karşılaştırması](outputs/metrics_comparison.png)
![Karmaşıklık Matrisleri](outputs/confusion_matrices.png)
![Akış Şeması](docs/M%C3%BC%C5%9Fteri%20Kayb%C4%B1%20Tahmin%20Ak%C4%B1%C5%9F%20%C5%9Eemas%C4%B1.png)

## Sınırlılıklar

- **Veri seti kapsamı:** IBM Telco Customer Churn verisi tek bir telekom senaryosuna aittir; farklı sektörlere veya güncel müşteri davranışlarına doğrudan genellenmeyebilir.
- **Sınıf dengesizliği ve Recall:** Kayıp (Churn) sınıfı azınlıkta olduğu için modellerin genel doğruluğu (özellikle Logistic Regression'da 0.8055) yüksek görünse de kayıp müşteriyi yakalama (Recall) değeri sınırlı kalmıştır.
- **Optimizasyon ve doğrulama:** Modeller temel ayarlarla çalıştırılmıştır; kapsamlı hiperparametre araması (`GridSearchCV`), çapraz doğrulama veya ileri topluluk (ensemble) modelleri dahil edilmemiştir.




