
# Glass Classification | Cam Türü Sınıflandırma

## 🇬🇧 English

### 1. Project Overview

This project focuses on classifying glass types based on their chemical composition using a Machine Learning classification algorithm.

### 2. Project Objective

The objective is to predict the type of glass by analyzing its chemical properties, such as refractive index and the concentrations of different chemical elements.

### 3. Dataset Description

The Glass dataset contains **214 records** and **10 columns**, including 9 chemical features and 1 target variable.

**Features:**
- RI: Refractive Index
- Na: Sodium
- Mg: Magnesium
- Al: Aluminum
- Si: Silicon
- K: Potassium
- Ca: Calcium
- Ba: Barium
- Fe: Iron

**Target Variable:**
- Type: Glass type classification label

The dataset includes six glass classes: 1, 2, 3, 5, 6, and 7. Class 4 is not represented in the dataset.

### 4. Exploratory Data Analysis (EDA)

The dataset was explored to understand its structure, feature distributions, and relationships between chemical properties.

The analysis included:
- Dataset structure and summary statistics
- Missing value checks
- Correlation analysis between features
- Feature distribution analysis

**Visualizations:**
- Correlation Heatmap
- Feature Distributions

### 5. Model

The following classification algorithm was implemented:

- Random Forest Classifier

The model was configured with 200 estimators and `random_state=42`.

### 6. Data Preprocessing & Model Evaluation

The dataset was divided into training and testing sets using an 80/20 split. Stratified sampling was applied to preserve class proportions.

The following preprocessing techniques were used:
- StandardScaler
- PowerTransformer (Yeo-Johnson)

Model performance was evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### 7. Results

The Random Forest Classifier achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 81.40% |
| Macro F1 Score | 0.81 |
| Weighted F1 Score | 0.81 |

### 8. Confusion Matrix & Feature Importance

Model predictions were examined using a normalized confusion matrix to evaluate classification performance across different glass types.

Feature importance analysis was also performed to identify the chemical features that contributed to the model's predictions.

**Visualizations:**
- Normalized Confusion Matrix
- Feature Importance

### 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Dataset Limitations

The dataset contains only 214 records, which limits the amount of data available for model training and evaluation. In addition, the distribution of samples across glass classes is uneven, and Class 4 is not represented.

These limitations should be considered when interpreting the model's performance and its ability to generalize to unseen data.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında

Bu projede, cam türlerinin kimyasal bileşimleri kullanılarak bir Makine Öğrenmesi sınıflandırma algoritması ile tahmin edilmesi amaçlanmıştır.

### 2. Projenin Amacı

Projenin amacı; kırılma indisi ve farklı kimyasal elementlerin oranları gibi özellikleri analiz ederek bir cam örneğinin hangi türe ait olduğunu tahmin etmektir.

### 3. Veri Seti Açıklaması

Glass veri seti, 9 kimyasal özellik ve 1 hedef değişken olmak üzere **214 kayıt ve 10 sütundan** oluşmaktadır.

**Özellikler:**
- RI: Kırılma İndisi
- Na: Sodyum
- Mg: Magnezyum
- Al: Alüminyum
- Si: Silisyum
- K: Potasyum
- Ca: Kalsiyum
- Ba: Baryum
- Fe: Demir

**Hedef Değişken:**
- Type: Cam türü sınıflandırma etiketi

Veri setinde 1, 2, 3, 5, 6 ve 7 olmak üzere altı cam sınıfı bulunmaktadır. 4 numaralı sınıf veri setinde yer almamaktadır.

### 4. Keşifsel Veri Analizi (EDA)

Veri setinin yapısını, özelliklerin dağılımlarını ve kimyasal özellikler arasındaki ilişkileri anlamak amacıyla keşifsel veri analizi yapılmıştır.

Analiz kapsamında:
- Veri setinin yapısı ve özet istatistikleri
- Eksik değer kontrolleri
- Özellikler arasındaki korelasyon analizi
- Özellik dağılımlarının incelenmesi

**Görselleştirmeler:**
- Korelasyon Isı Haritası
- Özellik Dağılımları

### 5. Model

Projede aşağıdaki sınıflandırma algoritması kullanılmıştır:

- Random Forest Classifier

Model, 200 ağaç ve `random_state=42` parametreleriyle yapılandırılmıştır.

### 6. Veri Ön İşleme ve Model Değerlendirme

Veri seti, eğitim ve test kümelerine %80-%20 oranında ayrılmıştır. Sınıfların oranlarını korumak amacıyla stratified sampling uygulanmıştır.

Kullanılan veri ön işleme yöntemleri:
- StandardScaler
- PowerTransformer (Yeo-Johnson)

Model performansı aşağıdaki metriklerle değerlendirilmiştir:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### 7. Sonuçlar

Random Forest Classifier modeli aşağıdaki sonuçları elde etmiştir:

| Metrik | Değer |
|---|---:|
| Accuracy | 81.40% |
| Macro F1 Score | 0.81 |
| Weighted F1 Score | 0.81 |

### 8. Karışıklık Matrisi ve Özellik Önem Analizi

Model tahminleri, farklı cam türlerindeki sınıflandırma performansını değerlendirmek amacıyla normalize edilmiş karışıklık matrisi kullanılarak incelenmiştir.

Ayrıca model tahminlerinde hangi kimyasal özelliklerin katkı sağladığını belirlemek amacıyla özellik önem analizi yapılmıştır.

**Görselleştirmeler:**
- Normalize Edilmiş Karışıklık Matrisi
- Özellik Önem Grafiği

### 9. Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları

Veri seti yalnızca 214 kayıt içermektedir. Bu durum, modelin eğitimi ve değerlendirilmesi için kullanılabilecek veri miktarını sınırlamaktadır. Ayrıca cam sınıflarındaki örnek sayıları dengeli değildir ve 4 numaralı sınıf veri setinde bulunmamaktadır.

Model performansı ve görülmemiş veriler üzerindeki genelleme yeteneği değerlendirilirken bu sınırlılıklar göz önünde bulundurulmalıdır.
