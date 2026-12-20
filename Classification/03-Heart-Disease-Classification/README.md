# Heart Disease Prediction | Kalp Hastalığı Tahmini

## 🇬🇧 English

### 1. Project Overview
This project focuses on predicting the presence of heart disease using machine learning classification algorithms. It includes exploratory data analysis, data preprocessing, model training, and performance evaluation.

### 2. Project Objective
The main objective is to compare different classification algorithms and evaluate their ability to predict heart disease based on patient-related clinical features.

### 3. Dataset Description
The dataset contains 270 records and 14 columns, including 13 clinical features and one target variable.

**Target Variable:**
- `Heart Disease`: Presence or Absence

**Features:**
- Age
- Sex
- Chest pain type
- BP
- Cholesterol
- FBS over 120
- EKG results
- Max HR
- Exercise angina
- ST depression
- Slope of ST
- Number of vessels fluro
- Thallium

The dataset does not contain any missing values.

### 4. Exploratory Data Analysis (EDA)
Exploratory data analysis was performed to understand the dataset and examine relationships between clinical features and heart disease.

The analysis included:
- Dataset structure and descriptive statistics
- Missing value analysis
- Correlation matrix and heatmap
- Heart disease distribution
- Age distribution by heart disease status
- Maximum heart rate comparison
- Blood pressure vs. cholesterol
- Gender distribution
- Gender distribution among heart disease cases

### 5. Models
Two classification algorithms were implemented and compared:

- Logistic Regression
- Random Forest Classifier

The dataset was divided into training and testing sets using an 80/20 split with stratification.

### 6. Model Evaluation
The models were evaluated using the following metrics:
- Accuracy
- Precision
- Recall
- F1 Score

Additional analyses included:
- Classification Report
- Confusion Matrix (Logistic Regression)
- Feature Coefficient Analysis (Logistic Regression)
- Feature Importance Analysis (Random Forest)

**Data Preprocessing:**
- StandardScaler was applied to the features used by Logistic Regression.
- Random Forest was trained using the original, unscaled features.

### 7. Results
The model performances are summarized below:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.85 | 0.85 | 0.85 |
| Random Forest | 0.83 | 0.83 | 0.83 |

Logistic Regression achieved slightly better performance than Random Forest in this experiment.

### 8. Feature Analysis & Confusion Matrix
Feature analysis was performed to examine the contribution of individual features to model predictions.

- Logistic Regression: Absolute coefficient values were analyzed.
- Random Forest: Feature importance values were examined.
- Confusion Matrix: Used to evaluate Logistic Regression predictions.

### 9. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Dataset Limitations
The dataset contains only 270 records, which limits the amount of information available for model training and evaluation. The results should therefore be interpreted within the scope of this dataset.

This project is intended for educational and machine learning practice purposes and should not be used as a substitute for professional medical diagnosis.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında
Bu proje, makine öğrenmesi sınıflandırma algoritmalarını kullanarak kalp hastalığının varlığını tahmin etmeye odaklanmaktadır. Keşifsel veri analizi, veri ön işleme, model eğitimi ve performans değerlendirme aşamalarını içermektedir.

### 2. Projenin Amacı
Bu projenin temel amacı, farklı sınıflandırma algoritmalarını karşılaştırmak ve hastalara ait klinik özellikleri kullanarak kalp hastalığını tahmin etme performanslarını değerlendirmektir.

### 3. Veri Seti Açıklaması
Veri seti, 13 klinik özellik ve bir hedef değişken olmak üzere toplam 14 sütun ve 270 kayıttan oluşmaktadır.

**Hedef Değişken:**
- `Heart Disease`: Presence (Var) / Absence (Yok)

**Özellikler:**
- Age (Yaş)
- Sex (Cinsiyet)
- Chest pain type (Göğüs ağrısı türü)
- BP (Kan basıncı)
- Cholesterol (Kolesterol)
- FBS over 120
- EKG results
- Max HR (Maksimum kalp atış hızı)
- Exercise angina
- ST depression
- Slope of ST
- Number of vessels fluro
- Thallium

Veri setinde eksik değer bulunmamaktadır.

### 4. Keşifsel Veri Analizi (EDA)
Veri setinin yapısını anlamak ve klinik özellikler ile kalp hastalığı arasındaki ilişkileri incelemek amacıyla keşifsel veri analizi yapılmıştır.

Analiz kapsamında:
- Veri setinin yapısı ve tanımlayıcı istatistikleri
- Eksik değer analizi
- Korelasyon matrisi ve ısı haritası
- Kalp hastalığı dağılımı
- Kalp hastalığı durumuna göre yaş dağılımı
- Maksimum kalp atış hızının karşılaştırılması
- Kan basıncı ve kolesterol ilişkisi
- Cinsiyet dağılımı
- Kalp hastalığı bulunan kişilerde cinsiyet dağılımı

### 5. Modeller
İki farklı sınıflandırma algoritması uygulanmış ve karşılaştırılmıştır:

- Logistic Regression
- Random Forest Classifier

Veri seti, sınıf dağılımını koruyacak şekilde %80 eğitim ve %20 test olarak ayrılmıştır.

### 6. Model Değerlendirme
Modeller aşağıdaki metrikler kullanılarak değerlendirilmiştir:
- Accuracy (Doğruluk)
- Precision (Kesinlik)
- Recall (Duyarlılık)
- F1 Score

Ek olarak aşağıdaki analizler gerçekleştirilmiştir:
- Sınıflandırma Raporu (Classification Report)
- Karmaşıklık Matrisi (Confusion Matrix – Logistic Regression)
- Özellik Katsayısı Analizi (Logistic Regression)
- Özellik Önem Derecesi Analizi (Random Forest)

**Veri Ön İşleme:**
- Logistic Regression modelinde StandardScaler uygulanmıştır.
- Random Forest modeli orijinal, ölçeklendirilmemiş özelliklerle eğitilmiştir.

### 7. Sonuçlar
Modellerin performans sonuçları aşağıda verilmiştir:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.85 | 0.85 | 0.85 |
| Random Forest | 0.83 | 0.83 | 0.83 |

Bu deneyde Logistic Regression, Random Forest modeline kıyasla biraz daha yüksek performans göstermiştir.

### 8. Özellik Analizi ve Karmaşıklık Matrisi
Model tahminlerinde özelliklerin etkisini incelemek amacıyla özellik analizi yapılmıştır.

- Logistic Regression: Mutlak katsayı değerleri analiz edilmiştir.
- Random Forest: Özellik önem dereceleri incelenmiştir.
- Confusion Matrix: Logistic Regression modelinin tahminlerini değerlendirmek için kullanılmıştır.

### 9. Kullanılan Teknolojiler
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları
Veri seti yalnızca 270 kayıt içermektedir. Bu durum, model eğitimi ve değerlendirmesi için kullanılabilecek bilgi miktarını sınırlandırmaktadır. Bu nedenle sonuçlar, veri setinin kapsamı çerçevesinde değerlendirilmelidir.

Bu proje eğitim ve makine öğrenmesi uygulamaları amacıyla hazırlanmıştır. Profesyonel tıbbi teşhisin yerine kullanılmamalıdır.
