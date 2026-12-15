
# Boston House Price Prediction | Boston Ev Fiyatı Tahmini

## 🇬🇧 English

### 1. Project Overview

This project focuses on predicting house prices using machine learning regression algorithms. The Boston Housing dataset is used to explore the relationships between housing characteristics and median house values.

### 2. Project Objective

The main objective is to develop and evaluate regression models that predict median house values based on various housing and socioeconomic features.

### 3. Dataset Description

The project uses the Boston Housing dataset.

- **Target Variable:** `MEDV` – Median value of owner-occupied homes (in $1000s).
- **Features:** 13 numerical features describing housing characteristics and socioeconomic factors.

### 4. Exploratory Data Analysis (EDA)

The following analyses were performed:

- Dataset structure and descriptive statistics.
- Missing value checks.
- Correlation matrix and heatmap.
- Distribution analysis of median house values.
- Scatter plots to examine the relationships between selected features and house values.

### 5. Models

A total of **13 regression algorithms** were implemented and evaluated.

Some of the algorithms used include:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Gradient Boosting
- XGBoost

The complete model implementations and comparisons are available in the Jupyter Notebook.

### 6. Model Evaluation

The dataset was split into training and testing sets:

- **Training Set:** 80%
- **Testing Set:** 20%
- **Random State:** 42

The models were evaluated using the following metrics:

- **R² Score:** Measures the proportion of variance explained by the model.
- **RMSE:** Measures the square root of the average squared prediction errors.
- **MAE:** Measures the average absolute prediction errors.

### 7. Results

The two best-performing models based on R² Score were:

| Model | R² Score |
|---|---:|
| Gradient Boosting | 0.9137 |
| XGBoost | 0.9058 |

Gradient Boosting achieved the highest R² Score, followed by XGBoost.

Detailed evaluation results for all 13 models are available in the notebook.

### 8. Residual Analysis

A Residuals Plot was used to examine the prediction errors of the Linear Regression model.

### 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Yellowbrick
- Jupyter Notebook

### 10. Dataset Limitations

The Boston Housing dataset is relatively old and may not fully represent current housing market conditions. Its variables reflect the characteristics and socioeconomic conditions of the period in which the data was collected. Therefore, the results should be interpreted within the context and limitations of the dataset.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında

Bu proje, makine öğrenmesi regresyon algoritmalarını kullanarak ev fiyatlarının tahmin edilmesine odaklanmaktadır. Boston Housing veri seti üzerinden konut özellikleri ile evlerin medyan değerleri arasındaki ilişkiler incelenmiştir.

### 2. Projenin Amacı

Projenin temel amacı, çeşitli konut ve sosyoekonomik özellikleri kullanarak evlerin medyan değerlerini tahmin eden regresyon modelleri geliştirmek ve bu modellerin performanslarını değerlendirmektir.

### 3. Veri Seti Açıklaması

Projede Boston Housing veri seti kullanılmıştır.

- **Hedef Değişken:** `MEDV` – Ev sahiplerinin oturduğu konutların medyan değeri (1000 dolar cinsinden).
- **Özellikler:** Konut özelliklerini ve sosyoekonomik faktörleri açıklayan 13 sayısal değişken.

### 4. Keşifsel Veri Analizi (EDA)

Veri seti üzerinde aşağıdaki analizler gerçekleştirilmiştir:

- Veri setinin yapısının ve tanımlayıcı istatistiklerinin incelenmesi.
- Eksik değer kontrolleri.
- Korelasyon matrisi ve ısı haritası.
- Evlerin medyan değerlerinin dağılım analizi.
- Seçilen değişkenler ile ev değerleri arasındaki ilişkileri inceleyen saçılım grafikleri.

### 5. Modeller

Projede toplam **13 farklı regresyon algoritması** uygulanmış ve değerlendirilmiştir.

Kullanılan algoritmalardan bazıları:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Gradient Boosting
- XGBoost

Tüm modellerin uygulama kodları ve ayrıntılı karşılaştırmaları Jupyter Notebook içerisinde bulunmaktadır.

### 6. Model Değerlendirme

Veri seti eğitim ve test kümelerine ayrılmıştır:

- **Eğitim Kümesi:** %80
- **Test Kümesi:** %20
- **Random State:** 42

Modeller aşağıdaki değerlendirme metrikleri kullanılarak incelenmiştir:

- **R² Score:** Modelin hedef değişkendeki varyansın ne kadarını açıkladığını ölçer.
- **RMSE:** Tahmin hatalarının karelerinin ortalamasının karekökünü ölçer.
- **MAE:** Tahmin hatalarının mutlak değerlerinin ortalamasını ölçer.

### 7. Sonuçlar

R² Score değerine göre en başarılı iki model:

| Model | R² Score |
|---|---:|
| Gradient Boosting | 0.9137 |
| XGBoost | 0.9058 |

Gradient Boosting en yüksek R² Score değerini elde etmiş, onu XGBoost takip etmiştir.

13 modelin tamamına ait ayrıntılı değerlendirme sonuçları Notebook içerisinde bulunmaktadır.

### 8. Artık Hata Analizi

Linear Regression modelinin tahmin hatalarını incelemek amacıyla Residuals Plot kullanılarak artık hata analizi gerçekleştirilmiştir.

### 9. Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Yellowbrick
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları

Boston Housing veri seti oldukça eskidir ve günümüz konut piyasası koşullarını tam olarak yansıtmayabilir. Veri setindeki değişkenler, verilerin toplandığı dönemin konut özelliklerini ve sosyoekonomik koşullarını yansıtmaktadır. Bu nedenle elde edilen sonuçlar, veri setinin kapsamı ve sınırlılıkları çerçevesinde değerlendirilmelidir.
