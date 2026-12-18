# Student Score Prediction | Öğrenci Puan Tahmini

## 🇬🇧 English

### 1. Project Overview
This project focuses on predicting students' exam scores using machine learning regression. The Students Score dataset is used to examine the relationship between study hours and exam scores.

### 2. Project Objective
The main objective is to build and evaluate a simple linear regression model that predicts student scores based on study hours.

### 3. Dataset Description
The project uses the Students Score dataset (`student_scores.csv`).

- **Target Variable:** Scores – Exam scores achieved by students.
- **Features:** 1 numerical feature (`Hours` – number of study hours).

### 4. Exploratory Data Analysis (EDA)
The following analyses were performed:

- Dataset structure (`df.info()`, `df.shape`) and descriptive statistics (`df.head()`, `df.tail()`, `df.describe()`).
- Missing value checks (`df.isnull().sum()`).
- Correlation analysis and heatmap (`output_15_0.png`, correlation between `Hours` and `Scores` is `0.9762`).
- Scatter plot examining the relationship between study hours and scores (`output_16_0.png`).

### 5. Models
A Linear Regression model (`LinearRegression`) was implemented and evaluated. The complete implementation is available in `student-score-prediction-regression.ipynb` and `student-score-prediction-regression.md`.

### 6. Model Evaluation
The dataset (25 rows) was split into training and testing sets:

- **Training Set:** 80%
- **Testing Set:** 20%
- **Random State:** 42

The model was evaluated using the following metrics:

- **R² Score:** Measures the proportion of variance explained by the model.
- **RMSE:** Measures the square root of the average squared prediction errors.

### 7. Results
On the test set, the Linear Regression model achieved:

- **R² Score:** `0.9678`
- **RMSE:** `4.3524`

Sample prediction for `9.5` study hours: `94.81` (`94.80663482122885`). Detailed outputs are available in the notebook and cleaned Markdown export.

### 8. Residual Analysis
A regression fit plot (`output_32_0.png`) was used to visually compare actual data points against the learned regression line.

### 9. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Dataset Limitations
The dataset is small (25 rows) and includes only a single feature (`Hours`). Other factors such as attendance, prior knowledge, sleep, and exam conditions are not captured, so predictions should be interpreted within these limits.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında
Bu proje, makine öğrenmesi regresyonu kullanarak öğrenci sınav puanlarının tahmin edilmesine odaklanmaktadır. Students Score veri seti üzerinden çalışma süresi ile sınav puanları arasındaki ilişki incelenmiştir.

### 2. Projenin Amacı
Projenin temel amacı, çalışma süresine göre öğrenci puanlarını tahmin eden bir basit doğrusal regresyon modeli geliştirmek ve performansını değerlendirmektir.

### 3. Veri Seti Açıklaması
Projede Students Score veri seti (`student_scores.csv`) kullanılmıştır.

- **Hedef Değişken:** Scores – Öğrencilerin aldığı sınav puanları.
- **Özellikler:** 1 sayısal değişken (`Hours` – çalışma süresi).

### 4. Keşifsel Veri Analizi (EDA)
Veri seti üzerinde aşağıdaki analizler gerçekleştirilmiştir:

- Veri setinin yapısının (`df.info()`, `df.shape`) ve tanımlayıcı istatistiklerinin (`df.head()`, `df.tail()`, `df.describe()`) incelenmesi.
- Eksik değer kontrolleri (`df.isnull().sum()`).
- Korelasyon analizi ve ısı haritası (`output_15_0.png`, `Hours` ve `Scores` korelasyonu `0.9762`).
- Çalışma süresi ile puanlar arasındaki ilişkiyi inceleyen saçılım grafiği (`output_16_0.png`).

### 5. Modeller
Projede Linear Regression (`LinearRegression`) modeli uygulanmış ve değerlendirilmiştir. Tüm uygulama kodları `student-score-prediction-regression.ipynb` ve `student-score-prediction-regression.md` dosyalarında bulunmaktadır.

### 6. Model Değerlendirme
Veri seti (25 satır) eğitim ve test kümelerine ayrılmıştır:

- **Eğitim Kümesi:** %80
- **Test Kümesi:** %20
- **Random State:** 42

Model aşağıdaki değerlendirme metrikleri kullanılarak incelenmiştir:

- **R² Score:** Modelin hedef değişkendeki varyansın ne kadarını açıkladığını ölçer.
- **RMSE:** Tahmin hatalarının karelerinin ortalamasının karekökünü ölçer.

### 7. Sonuçlar
Test kümesinde Linear Regression modelinin sonuçları:

- **R² Score:** `0.9678`
- **RMSE:** `4.3524`

`9.5` saat çalışma süresi için örnek tahmin: `94.81` (`94.80663482122885`). Ayrıntılı çıktılar Notebook ve temizlenmiş Markdown dosyasında bulunmaktadır.

### 8. Artık Hata Analizi
Gerçek veri noktaları ile modelin öğrendiği regresyon doğrusunu görsel olarak karşılaştırmak için regresyon uyum grafiği (`output_32_0.png`) kullanılmıştır.

### 9. Kullanılan Teknolojiler
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları
Veri seti küçüktür (25 satır) ve yalnızca tek bir özellik (`Hours`) içermektedir. Devam durumu, ön bilgi, uyku düzeni ve sınav koşulları gibi etkenler veri setinde yer almadığından sonuçlar bu sınırlılıklar çerçevesinde değerlendirilmelidir.
