# Gender Classification | Cinsiyet Sınıflandırması

## 🇬🇧 English

### 1. Project Overview

This project focuses on gender classification using categorical preference data. The dataset contains information about individuals' favorite colors, music genres, beverages, and soft drinks.

### 2. Project Objective

The main objective is to build and compare different classification models to predict gender based on categorical preference features.

### 3. Dataset Description

The dataset consists of 66 records and 5 columns.

- **Target Variable:** Gender (F/M)
- **Features:**
  - Favorite Color
  - Favorite Music Genre
  - Favorite Beverage
  - Favorite Soft Drink

### 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and examine the distribution of categorical variables.

The analysis included:

- Dataset structure and summary
- Missing value checks
- Gender distribution
- Favorite music genre distribution by gender
- Favorite beverage distribution
- Favorite color distribution by gender

### 5. Models

A total of 8 classification algorithms were implemented and compared.

Some of the algorithms used in this project include:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- K-Nearest Neighbors (KNN)

All model implementations and comparisons are available in the Jupyter Notebook.

### 6. Model Evaluation

Categorical input features were transformed using One-Hot Encoding, and the target variable was numerically encoded.

The dataset was divided into training and testing sets using two different ratios:

- **80% Training – 20% Testing:** Used in the initial model experiments.
- **70% Training – 30% Testing:** Used in the main algorithm comparison.

The models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score

Confusion Matrix and Classification Report were also used to examine model performance.

### 7. Results

Gradient Boosting Classifier achieved different accuracy scores in the two experiments.

**Initial Model Experiment (80/20 Split):**

| Model | Accuracy |
|---|---:|
| Gradient Boosting Classifier | 71.43% |

**Main Algorithm Comparison (70/30 Split):**

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Gradient Boosting Classifier | 0.50 | 0.50 |

The model achieved higher accuracy in the initial experiment using the 80/20 split. Its performance was lower in the main algorithm comparison using the 70/30 split.

### 8. Confusion Matrix

A confusion matrix was used to examine the classification results and compare the predicted labels with the actual labels.

### 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Dataset Limitations

The dataset contains only 66 records and a limited number of categorical preference features. Its small size and limited feature diversity may affect the models' ability to learn generalizable patterns. Therefore, the results should be interpreted within the limitations of the dataset.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında

Bu proje, kategorik tercih verilerini kullanarak cinsiyet sınıflandırması yapmayı amaçlamaktadır. Veri seti, bireylerin favori renkleri, müzik türleri, içecekleri ve gazlı içecekleri hakkında bilgiler içermektedir.

### 2. Projenin Amacı

Bu projenin temel amacı, kategorik tercih özelliklerinden yararlanarak cinsiyeti tahmin etmek için farklı sınıflandırma modelleri geliştirmek ve bu modellerin performanslarını karşılaştırmaktır.

### 3. Veri Seti Açıklaması

Veri seti 66 gözlem ve 5 sütundan oluşmaktadır.

- **Hedef Değişken:** Gender (F/M)
- **Özellikler:**
  - Favorite Color (Favori Renk)
  - Favorite Music Genre (Favori Müzik Türü)
  - Favorite Beverage (Favori İçecek)
  - Favorite Soft Drink (Favori Gazlı İçecek)

### 4. Keşifsel Veri Analizi (EDA)

Veri setini daha iyi anlamak ve kategorik değişkenlerin dağılımlarını incelemek amacıyla Keşifsel Veri Analizi yapılmıştır.

Analiz kapsamında:

- Veri setinin yapısı ve genel özeti
- Eksik değer kontrolleri
- Cinsiyet dağılımı
- Cinsiyete göre favori müzik türü dağılımı
- Favori içecek dağılımı
- Cinsiyete göre favori renk dağılımı

incelenmiştir.

### 5. Modeller

Proje kapsamında toplam 8 farklı sınıflandırma algoritması uygulanmış ve karşılaştırılmıştır.

Kullanılan algoritmalardan bazıları:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- K-Nearest Neighbors (KNN)

Tüm model uygulamaları ve karşılaştırmaları Jupyter Notebook içerisinde yer almaktadır.

### 6. Model Değerlendirme

Kategorik giriş özellikleri One-Hot Encoding yöntemiyle dönüştürülmüş, hedef değişken ise sayısal olarak kodlanmıştır.

Veri seti iki farklı oranda eğitim ve test kümelerine ayrılmıştır:

- **%80 Eğitim – %20 Test:** İlk model denemelerinde kullanılmıştır.
- **%70 Eğitim – %30 Test:** Ana algoritma karşılaştırmasında kullanılmıştır.

Modeller aşağıdaki değerlendirme metrikleriyle incelenmiştir:

- Accuracy (Doğruluk)
- Precision (Kesinlik)
- Recall (Duyarlılık)
- F1 Score

Ayrıca model performanslarını incelemek için Confusion Matrix ve Classification Report kullanılmıştır.

### 7. Sonuçlar

Gradient Boosting Classifier, iki farklı deneyde farklı doğruluk oranları elde etmiştir.

**İlk Model Denemesi (%80 Eğitim – %20 Test):**

| Model | Accuracy |
|---|---:|
| Gradient Boosting Classifier | %71,43 |

**Ana Algoritma Karşılaştırması (%70 Eğitim – %30 Test):**

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Gradient Boosting Classifier | 0.50 | 0.50 |

Model, %80/%20 veri bölme oranıyla gerçekleştirilen ilk denemede daha yüksek doğruluk elde etmiştir. %70/%30 oranıyla yapılan ana algoritma karşılaştırmasında ise performansı daha düşük olmuştur.

### 8. Confusion Matrix

Sınıflandırma sonuçlarını incelemek ve modelin tahmin ettiği etiketleri gerçek etiketlerle karşılaştırmak amacıyla Confusion Matrix kullanılmıştır.

### 9. Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları

Veri seti yalnızca 66 gözlemden ve sınırlı sayıda kategorik tercih özelliğinden oluşmaktadır. Veri setinin küçük olması ve özellik çeşitliliğinin sınırlı kalması, modellerin genellenebilir örüntüler öğrenmesini etkileyebilir. Bu nedenle elde edilen sonuçlar, veri setinin kapsamı ve sınırlılıkları çerçevesinde değerlendirilmelidir.
