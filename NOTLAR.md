# Proje Notları

- **Veri seti:** IBM Telco Customer Churn (`TotalCharges` sayısal dönüşüm sonrası eksik değerler medyan ile dolduruldu, kategorik sütunlar One-Hot Encoding ile işlendi, `Churn` hedefi 0/1 kodlandı).
- **Modeller:** Logistic Regression, Decision Tree ve kNN stratified %80/%20 train-test ayrımıyla değerlendirildi.
- **Sonuçlar:**
  - En iyi genel model: **Logistic Regression** (Accuracy: 0.8055, Precision: 0.6572, Recall: 0.5588, F1: 0.6040, ROC-AUC: 0.8419)
  - En yüksek Recall: **kNN** (0.5749)
  - En düşük Recall: **Decision Tree** (0.5053)
- **Çıktılar:** `outputs/` altında CSV, JSON, MD ve PNG dosyaları üretildi.
