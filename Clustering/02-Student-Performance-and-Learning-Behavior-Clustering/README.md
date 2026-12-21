

# Student Performance and Learning Behavior – Clustering | Öğrenci Performansı ve Öğrenme Davranışı – Kümeleme

## 🇬🇧 English

### 1. Project Overview

This project applies the K-Means Clustering algorithm to identify meaningful student groups based on their learning behavior, motivation, psychological characteristics, and access to educational resources.

Three different feature groups are analyzed and compared using clustering evaluation metrics. Finally, the selected features are combined to build a comprehensive clustering model.

### 2. Project Objective

The main objective is to group students into meaningful clusters based on their learning behavior, motivation, and access to educational resources using the K-Means clustering algorithm.

### 3. Dataset Description

The dataset contains 14,003 records and 16 columns.

- **Missing Values:** None

**Feature groups used for clustering:**

- **Behavior:**
  - `StudyHours`
  - `Attendance`
  - `AssignmentCompletion`
  - `Discussions`
  - `OnlineCourses`
  - `Extracurricular`

- **Psychology + Behavior:**
  - `StudyHours`
  - `Attendance`
  - `Motivation`
  - `StressLevel`
  - `AssignmentCompletion`

- **Resources & Technology:**
  - `Resources`
  - `Internet`
  - `EduTech`
  - `OnlineCourses`

**Additional Columns:**

- `ExamScore`
- `FinalGrade`

These academic performance columns were not included in the clustering model. They were used only for post-clustering interpretation.

### 4. Exploratory Data Analysis (EDA)

Exploratory data analysis was performed to understand the dataset structure, statistical properties, and relationships between features.

The analysis included:

- Dataset structure and descriptive statistics
- Missing value analysis
- Dataset dimensions and column names
- Correlation matrix and heatmap

### 5. Data Preprocessing

Three different feature groups were created to examine student profiles from different perspectives.

StandardScaler was applied to standardize the selected features before clustering.

The feature groups were:

- Behavior
- Psychology + Behavior
- Resources & Technology

### 6. Clustering Methods

The K-Means algorithm was used to group students according to similarities in their selected features.

The following methods were used to evaluate clustering quality and explore the appropriate number of clusters:

- Silhouette Score
- Elbow Method (WCSS)
- KElbowVisualizer

The Silhouette Scores obtained for the three feature groups were:

| Feature Group | Silhouette Score |
|---|---:|
| Behavior | 0.1812 |
| Psychology | 0.1582 |
| Resources | 0.4050 |

The Resources feature group achieved the highest Silhouette Score among the three groups.

For the final clustering analysis, the selected behavioral, psychological, and resource-related features were combined.

Silhouette Scores were evaluated for cluster counts ranging from 2 to 9:

| Number of Clusters | Silhouette Score |
|---|---:|
| 2 | 0.1001 |
| 3 | 0.0998 |
| 4 | 0.1036 |
| 5 | 0.0998 |
| 6 | 0.0901 |
| 7 | 0.0994 |
| 8 | 0.1037 |
| 9 | 0.1018 |

The final K-Means model was configured with 5 clusters, considering the Elbow Method and the interpretability of the resulting groups.

### 7. Results

The final K-Means model grouped the students into 5 clusters based on their learning behavior, psychological characteristics, and access to educational resources.

| Cluster | Student Group | Student Count | Share |
|---|---|---:|---:|
| 0 | High-Stress Core | 4,424 | 31.59% |
| 1 | Resource-Advantaged Steady | 1,043 | 7.45% |
| 2 | Balanced Majority | 3,763 | 26.87% |
| 3 | Low-Stress High-Exam | 1,866 | 13.33% |
| 4 | High-Stress High-Effort | 2,907 | 20.76% |

The clusters were interpreted by examining student counts, learning behavior, attendance, assignment completion, motivation, stress levels, resource access, and academic performance.

### 8. Visual Analysis

The following visualizations were used to examine the dataset and clustering results:

- Correlation Heatmap
- Silhouette Score Comparison
- Elbow Method for Behavior Features
- Elbow Method for Psychology Features
- Elbow Method for Resources Features
- WCSS Comparison of Feature Groups
- KElbowVisualizer for Behavior Features
- KElbowVisualizer for Psychology Features
- KElbowVisualizer for Resources Features
- Final Elbow Method

### 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Yellowbrick
- K-Means Clustering
- StandardScaler
- Silhouette Score
- Elbow Method
- Jupyter Notebook

### 10. Dataset Limitations

The clustering analysis is based on behavioral, psychological, and resource-related features. ExamScore and FinalGrade were excluded from the model inputs and used only to interpret the resulting clusters.

The identified clusters represent similarities in the selected features rather than definitive categories of student ability or academic success.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında

Bu projede, öğrencileri öğrenme davranışları, motivasyonları, psikolojik özellikleri ve eğitim kaynaklarına erişimleri doğrultusunda anlamlı gruplara ayırmak amacıyla K-Means Kümeleme algoritması kullanılmıştır.

Üç farklı özellik grubu analiz edilerek kümeleme değerlendirme metrikleriyle karşılaştırılmıştır. Son aşamada seçilen özellikler birleştirilerek kapsamlı bir kümeleme modeli oluşturulmuştur.

### 2. Projenin Amacı

Projenin temel amacı, öğrencileri öğrenme davranışları, motivasyonları ve eğitim kaynaklarına erişimlerine göre K-Means kümeleme algoritmasını kullanarak anlamlı gruplara ayırmaktır.

### 3. Veri Seti Açıklaması

Veri seti 14.003 kayıt ve 16 sütundan oluşmaktadır.

- **Eksik Değer:** Bulunmamaktadır.

**Kümeleme için kullanılan özellik grupları:**

- **Davranış:**
  - `StudyHours`
  - `Attendance`
  - `AssignmentCompletion`
  - `Discussions`
  - `OnlineCourses`
  - `Extracurricular`

- **Psikoloji + Davranış:**
  - `StudyHours`
  - `Attendance`
  - `Motivation`
  - `StressLevel`
  - `AssignmentCompletion`

- **Kaynaklar ve Teknoloji:**
  - `Resources`
  - `Internet`
  - `EduTech`
  - `OnlineCourses`

**Ek Sütunlar:**

- `ExamScore`
- `FinalGrade`

Bu akademik performans sütunları kümeleme modeline dahil edilmemiştir. Yalnızca kümeleme sonrasında elde edilen grupları yorumlamak amacıyla kullanılmıştır.

### 4. Keşifsel Veri Analizi (EDA)

Veri setinin yapısını, istatistiksel özelliklerini ve değişkenler arasındaki ilişkileri anlamak amacıyla keşifsel veri analizi yapılmıştır.

Analiz kapsamında:

- Veri setinin yapısı ve tanımlayıcı istatistikleri
- Eksik değer analizi
- Veri setinin boyutu ve sütun isimleri
- Korelasyon matrisi ve ısı haritası

### 5. Veri Ön İşleme

Öğrenci profillerini farklı açılardan incelemek amacıyla üç farklı özellik grubu oluşturulmuştur.

Kümeleme öncesinde seçilen özelliklere StandardScaler uygulanarak standartlaştırma yapılmıştır.

Oluşturulan özellik grupları:

- Davranış
- Psikoloji + Davranış
- Kaynaklar ve Teknoloji

### 6. Kümeleme Yöntemleri

Öğrencileri seçilen özellikler bakımından benzerliklerine göre gruplandırmak amacıyla K-Means algoritması kullanılmıştır.

Kümeleme kalitesini değerlendirmek ve uygun küme sayısını incelemek amacıyla aşağıdaki yöntemlerden yararlanılmıştır:

- Silhouette Score
- Elbow Method (WCSS)
- KElbowVisualizer

Üç farklı özellik grubu için elde edilen Silhouette Skorları:

| Özellik Grubu | Silhouette Skoru |
|---|---:|
| Davranış | 0.1812 |
| Psikoloji | 0.1582 |
| Kaynaklar | 0.4050 |

Kaynaklar özellik grubu, üç grup arasında en yüksek Silhouette Skorunu elde etmiştir.

Nihai kümeleme analizi için davranışsal, psikolojik ve kaynaklarla ilgili özellikler birleştirilmiştir.

2 ile 9 arasındaki küme sayıları için Silhouette Skorları hesaplanmıştır:

| Küme Sayısı | Silhouette Skoru |
|---|---:|
| 2 | 0.1001 |
| 3 | 0.0998 |
| 4 | 0.1036 |
| 5 | 0.0998 |
| 6 | 0.0901 |
| 7 | 0.0994 |
| 8 | 0.1037 |
| 9 | 0.1018 |

Elbow Yöntemi ve elde edilen grupların yorumlanabilirliği dikkate alınarak nihai K-Means modeli 5 küme olacak şekilde yapılandırılmıştır.

### 7. Sonuçlar

Nihai K-Means modeli, öğrencileri öğrenme davranışları, psikolojik özellikleri ve eğitim kaynaklarına erişimleri doğrultusunda 5 kümeye ayırmıştır.

| Küme | Öğrenci Grubu | Öğrenci Sayısı | Oran |
|---|---|---:|---:|
| 0 | Yüksek Stresli Ana Kitle | 4.424 | 31.59% |
| 1 | Kaynak Avantajlı Devamlı | 1.043 | 7.45% |
| 2 | Dengeli Çoğunluk | 3.763 | 26.87% |
| 3 | Düşük Stresli Yüksek Sınav | 1.866 | 13.33% |
| 4 | Yüksek Stresli Çalışkan | 2.907 | 20.76% |

Kümeler; öğrenci sayıları, öğrenme davranışları, devam durumu, ödev tamamlama, motivasyon, stres seviyeleri, kaynak erişimi ve akademik performans incelenerek yorumlanmıştır.

### 8. Görsel Analiz

Veri setini ve kümeleme sonuçlarını incelemek amacıyla aşağıdaki görselleştirmeler kullanılmıştır:

- Korelasyon Isı Haritası
- Silhouette Skoru Karşılaştırması
- Davranış Özellikleri için Elbow Method
- Psikoloji Özellikleri için Elbow Method
- Kaynaklar Özellikleri için Elbow Method
- Özellik Gruplarının WCSS Karşılaştırması
- Davranış Özellikleri için KElbowVisualizer
- Psikoloji Özellikleri için KElbowVisualizer
- Kaynaklar Özellikleri için KElbowVisualizer
- Nihai Elbow Method

### 9. Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Yellowbrick
- K-Means Kümeleme
- StandardScaler
- Silhouette Skoru
- Elbow Yöntemi
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları

Kümeleme analizi davranışsal, psikolojik ve kaynaklarla ilgili özellikler üzerinden gerçekleştirilmiştir. ExamScore ve FinalGrade model girdilerine dahil edilmemiş, yalnızca elde edilen kümeleri yorumlamak amacıyla kullanılmıştır.

Elde edilen kümeler, öğrencilerin yetenek veya akademik başarılarına ilişkin kesin sınıflandırmaları değil, seçilen özellikler bakımından benzerliklerini temsil etmektedir.
