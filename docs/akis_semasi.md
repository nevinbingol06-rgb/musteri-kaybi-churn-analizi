# Proje Akış Şeması

```text
[Başlangıç: IBM Telco Customer Churn Veri Seti]
       │
       ▼
[Veri Yükleme & EDA]
  - Eksik değer, veri tipleri ve sınıf dağılımı
       │
       ▼
[Ön İşleme]
  - Temizlik, Encoding, Scaling (özellikle kNN için)
       │
       ▼
[Train / Test Split]
       │
       ├──► Logistic Regression
       ├──► Decision Tree
       └──► kNN
       │
       ▼
[Değerlendirme]
  - Accuracy, Precision, Recall, F1, ROC-AUC
       │
       ▼
[Çıktıların Kaydedilmesi]
  - outputs/ (CSV, JSON, MD, PNG)
       │
       ▼
[Bitiş]
