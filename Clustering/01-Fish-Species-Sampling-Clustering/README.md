
# Fish Species Clustering | Balık Türlerinin Kümelenmesi

## 🇬🇧 English

### 1. Project Overview
This project applies unsupervised machine learning techniques to group fish based on their physical characteristics, including length, weight, and weight-to-length ratio.

### 2. Project Objective
The main objective is to explore similarities between fish based on their physical measurements and identify groups using the K-Means clustering algorithm.

### 3. Dataset Description
The dataset contains 4,080 records and 4 columns, representing 9 different fish species.

**Features used for clustering:**
- `length`: Fish length (cm)
- `weight`: Fish weight (g)
- `w_l_ratio`: Weight-to-length ratio

**Additional Column:**
- `species`: Fish species name

The `species` column was not included in the clustering model. It was used to compare the resulting clusters with the original species information.

The dataset does not contain any missing values.

### 4. Exploratory Data Analysis (EDA)
Exploratory data analysis was performed to understand the dataset and examine the distributions and relationships between fish measurements.

The analysis included:
- Dataset structure and descriptive statistics
- Missing value analysis
- Correlation matrix and heatmap
- Fish species distribution
- Length and weight distribution by fish species
- Pairplot of physical features by species

### 5. Data Preprocessing
Three numerical features were selected for clustering:
- Length
- Weight
- Weight-to-length ratio

StandardScaler was applied to standardize the selected features before the final clustering analysis.

### 6. Clustering Methods
The K-Means algorithm was used to group fish based on their physical characteristics.

The following methods were used to explore the appropriate number of clusters:
- Silhouette Score
- Elbow Method (WCSS)
- KElbowVisualizer

Silhouette Scores were evaluated for cluster counts ranging from 2 to 9. The highest score was obtained with 3 clusters (0.633).

The final K-Means model was configured with 4 clusters.

An additional visualization with 9 clusters was also created during the exploratory analysis.

### 7. Results
The final K-Means model grouped the fish into 4 clusters based on their physical characteristics.

The resulting groups were visualized using length and weight measurements. The cluster distribution was also compared visually with the original fish species information.

### 8. Visual Analysis
The following visualizations were used to examine the data and clustering results:
- Correlation Heatmap
- Length-Weight Distribution by Fish Species
- Pairplot of Fish Species
- Silhouette Score Comparison
- Elbow Method (WCSS)
- KElbowVisualizer
- K-Means Cluster Visualization
- Cluster Analysis Based on Length and Weight

### 9. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Yellowbrick
- Jupyter Notebook

### 10. Dataset Limitations
The clustering analysis is based on three physical features: length, weight, and weight-to-length ratio. Therefore, the identified clusters represent similarities in these selected measurements rather than definitive biological classifications of fish species.

---

## 🇹🇷 Türkçe

### 1. Proje Hakkında
Bu projede balıklar; boy, ağırlık ve ağırlık-boy oranı gibi fiziksel özelliklerine göre gruplandırılarak denetimsiz makine öğrenmesi yöntemleri uygulanmıştır.

### 2. Projenin Amacı
Projenin temel amacı, balıkların fiziksel ölçümlerine göre benzerliklerini incelemek ve K-Means kümeleme algoritmasını kullanarak gruplar oluşturmaktır.

### 3. Veri Seti Açıklaması
Veri seti, 9 farklı balık türünü temsil eden 4.080 kayıt ve 4 sütundan oluşmaktadır.

**Kümeleme için kullanılan özellikler:**
- `length`: Balığın boyu (cm)
- `weight`: Balığın ağırlığı (g)
- `w_l_ratio`: Ağırlık-boy oranı

**Ek Sütun:**
- `species`: Balık türü adı

`species` sütunu kümeleme modeline dahil edilmemiştir. Elde edilen kümeleri gerçek balık türü bilgileriyle görsel olarak karşılaştırmak amacıyla kullanılmıştır.

Veri setinde eksik değer bulunmamaktadır.

### 4. Keşifsel Veri Analizi (EDA)
Veri setini anlamak ve balıkların fiziksel ölçümleri arasındaki dağılım ve ilişkileri incelemek amacıyla keşifsel veri analizi yapılmıştır.

Analiz kapsamında:
- Veri setinin yapısı ve tanımlayıcı istatistikleri
- Eksik değer analizi
- Korelasyon matrisi ve ısı haritası
- Balık türlerinin dağılımı
- Balık türlerine göre boy ve ağırlık dağılımı
- Fiziksel özelliklerin türlere göre Pairplot analizi

### 5. Veri Ön İşleme
Kümeleme işlemi için üç sayısal özellik seçilmiştir:
- Boy
- Ağırlık
- Ağırlık-boy oranı

Son kümeleme analizi öncesinde seçilen özelliklere StandardScaler uygulanarak ölçeklendirme yapılmıştır.

### 6. Kümeleme Yöntemleri
Balıkları fiziksel özelliklerine göre gruplandırmak için K-Means algoritması kullanılmıştır.

Uygun küme sayısını incelemek amacıyla aşağıdaki yöntemlerden yararlanılmıştır:
- Silhouette Score
- Elbow Method (WCSS)
- KElbowVisualizer

Silhouette Score değerleri 2 ile 9 arasındaki küme sayıları için hesaplanmıştır. En yüksek skor 3 kümede elde edilmiştir (0.633).

Son K-Means modeli ise 4 küme olacak şekilde yapılandırılmıştır.

Keşifsel analiz aşamasında ayrıca 9 kümeli bir görselleştirme de oluşturulmuştur.

### 7. Sonuçlar
Son K-Means modeli, balıkları fiziksel özelliklerine göre 4 kümeye ayırmıştır.

Elde edilen gruplar boy ve ağırlık ölçümleri üzerinden görselleştirilmiştir. Ayrıca küme dağılımları, veri setindeki gerçek balık türleriyle görsel olarak karşılaştırılmıştır.

### 8. Görsel Analiz
Veri setini ve kümeleme sonuçlarını incelemek amacıyla aşağıdaki görselleştirmeler kullanılmıştır:
- Korelasyon Isı Haritası
- Balık Türlerine Göre Boy-Ağırlık Dağılımı
- Balık Türlerine Göre Pairplot
- Silhouette Score Karşılaştırması
- Elbow Method (WCSS)
- KElbowVisualizer
- K-Means Küme Görselleştirmesi
- Boy ve Ağırlığa Göre Kümeleme Analizi

### 9. Kullanılan Teknolojiler
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Yellowbrick
- Jupyter Notebook

### 10. Veri Setinin Sınırlılıkları
Kümeleme analizi yalnızca boy, ağırlık ve ağırlık-boy oranı olmak üzere üç fiziksel özellik üzerinden gerçekleştirilmiştir. Bu nedenle elde edilen kümeler, balık türlerinin kesin biyolojik sınıflandırmasını değil, seçilen fiziksel ölçümlere göre benzerliklerini temsil etmektedir.
