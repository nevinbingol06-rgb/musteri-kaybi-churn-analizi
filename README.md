# Müşteri Kaybı (Churn) Sınıflandırması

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




