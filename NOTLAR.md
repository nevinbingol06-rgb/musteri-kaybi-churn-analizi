# Proje Notları

- **Veri seti:** IBM Telco Customer Churn.
- `TotalCharges` sütunundaki veriler sayısal formata dönüştürüldü. Oluşan eksik değerler medyan ile dolduruldu.
- Kategorik sütunlar One-Hot Encoding yöntemiyle işlendi.
- `Churn` hedef değişkeni 0 ve 1 olarak kodlandı.
- **Modeller:** Logistic Regression, Decision Tree ve kNN.
- Veri seti stratified yöntemiyle %80 eğitim, %20 test olarak ayrıldı.

## Model Sonuçları

- En iyi genel model: Logistic Regression.
- Accuracy: 0.8055
- Precision: 0.6572
- Recall: 0.5588
- F1: 0.6040
- ROC-AUC: 0.8419

- En yüksek Recall: kNN (0.5749).
- En düşük Recall: Decision Tree (0.5053).

## Üretilen Çıktılar

`outputs/` klasöründe modellerin karşılaştırma sonuçları CSV, JSON, MD formatlarında ve grafikler PNG formatında kaydedilmiştir.
