# Proje Notları 

## Ne Denedim, Ne Yanlış Gitti, Nasıl Düzelttim?
Veri tipi ve eksik değer sorunu (TotalCharges): İlk incelemede TotalCharges sütununda sayısal dönüşümü bozan boş/metin değerler bulundu ve doğrudan modele vermek hata/tutarsızlık riski oluşturdu. Bu sorunu pd.to_numeric(df["TotalCharges"], errors="coerce") ile geçersiz değerleri NaN yaparak ve sayısal boru hattında SimpleImputer(strategy="median") kullanarak düzelttim.
Kimlik sütunu ve hedef kodlama (customerID, Churn): customerID sütunu her müşteri için benzersiz olduğundan modele anlamlı bir örüntü katmak yerine ezberleme riski oluşturuyordu. Bu sütunu df.drop(columns=["customerID"], errors="ignore") ile çıkardım ve Churn hedef değişkenini "Yes" -> 1, diğer değerler -> 0 olacak şekilde target sütununa kodladım.
Ölçekleme ve veri sızıntısı riski: Farklı ölçeklerdeki sayısal sütunlar özellikle mesafe tabanlı kNN modelinin performansını bozabiliyordu ve ön işleme adımlarını bölmeden önce uygulamak test verisinden eğitim sürecine bilgi sızmasına yol açacaktı. Bu nedenle sayısal (median + StandardScaler) ve kategorik (most_frequent + OneHotEncoder(handle_unknown="ignore")) işlemleri ColumnTransformer ve Pipeline içine alarak fit() işleminin yalnızca X_train üzerinde yapılmasını sağladım.
Sınıf dengesizliği ve yetersiz tek metrik kullanımı: Test setinde Churn = 1 oranı %26,54 (374 / 1.409) olduğu için yalnızca Accuracy değerine bakmak modellerin kayıp müşteriyi yakalama başarısını gizliyordu. train_test_split adımında stratify=y kullanarak sınıf oranını korudum ve değerlendirmeye Precision, Recall, F1, ROC-AUC ile birlikte karmaşıklık matrislerini ekledim.
Model karmaşıklığı ve temel hiperparametre seçimi: Karar ağacının aşırı öğrenmesini (overfitting) sınırlamak için DecisionTreeClassifier(max_depth=6) kullandım; LogisticRegression yakınsama uyarısı almamak için max_iter=1000 ve kNN için n_neighbors=7 değerlerini seçtim.
Dokümantasyon ve çıktı tutarsızlığı: README.md dosyasındaki tabloda kNN için ROC_AUC değeri 0.8049 olarak kalmıştı, ancak outputs/model_comparison.csv, .json ve .md dosyalarındaki güncel değer 0.8052 idi. README.md tablosunu outputs/ klasöründeki gerçek çıktılarla birebir eşleşecek şekilde 0.8052 olarak güncelledim ve veri kaynağının erişim tarihini ekledim.

## Uygulanan Yöntem Özeti

Veri seti: IBM Telco Customer Churn
Bölünme: Stratified %80 eğitim / %20 test (random_state=42, test seti 1.409 örnek)
Modeller: Logistic Regression, Decision Tree, kNN

## Elde Edilen Model Sonuçları

En iyi genel model: Logistic Regression
 Accuracy: 0.8055
 Precision: 0.6572
 Recall: 0.5588
 F1: 0.6040
 ROC-AUC: 0.8419
En yüksek Recall: kNN (0.5749, TP=215, FN=159, FP=172)
En düşük Recall: Decision Tree (0.5053, TP=189, FN=185, FP=109)

## Üretilen Çıktılar

outputs/ klasöründe karşılaştırma sonuçları CSV, JSON ve MD formatlarında; metrik grafiği ve karmaşıklık matrisleri ise PNG formatında kaydedilmiştir.


- **Veri seti:** IBM Telco Customer Churn.
- `TotalCharges` sütunundaki veriler sayısal formata dönüştürüldü. Oluşan eksik değerler medyan ile dolduruldu.
- Kategorik sütunlar One-Hot Encoding yöntemiyle işlendi.
- `Churn` hedef değişkeni 0 ve 1 olarak kodlandı.
- **Modeller:** Logistic Regression, Decision Tree ve kNN.
- Veri seti stratified yöntemiyle %80 eğitim, %20 test olarak ayrıldı.


