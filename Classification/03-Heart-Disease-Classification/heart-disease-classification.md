```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: [https://github.com/kaggle/docker-python](https://github.com/kaggle/docker-python)
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
```

```text
/kaggle/input/heart-disease-prediction-dataset/Heart_Disease_Prediction.csv
```

### Heart Disease Prediction-ML-Classification
### Kalp Hastalığı Tahmini-ML-Sınıflandırma

<img src = 'https://dvl2h13awlxkt.cloudfront.net/assets/general-images/Knowledge/_1200x630_crop_center-center_82_none/CVD-iStock-1266230179.jpg?mtime=1653282867'>

*This project aims to predict whether an individual has heart disease using clinical data belonging to patients, constituting a binary classification problem.*

```python
#Bu proje, hastalara ait klinik verileri kullanarak bir kişinin 
#kalp hastalığına sahip olup olmadığını tahmin etmeyi 
#amaçlayan bir ikili sınıflandırma (binary classification) problemidir.
```

```python
import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
sns.set(style="whitegrid")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


import warnings
warnings.filterwarnings('ignore')
```

```python
df = pd.read_csv('/kaggle/input/heart-disease-prediction-dataset/Heart_Disease_Prediction.csv')
```

### EDA

```python
df.head()
```

| | Age | Sex | Chest pain type | BP | Cholesterol | FBS over 120 | EKG results | Max HR | Exercise angina | ST depression | Slope of ST | Number of vessels fluro | Thallium | Heart Disease |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 70 | 1 | 4 | 130 | 322 | 0 | 2 | 109 | 0 | 2.4 | 2 | 3 | 3 | Presence |
| **1** | 67 | 0 | 3 | 115 | 564 | 0 | 2 | 160 | 0 | 1.6 | 2 | 0 | 7 | Absence |
| **2** | 57 | 1 | 2 | 124 | 261 | 0 | 0 | 141 | 0 | 0.3 | 1 | 0 | 7 | Presence |
| **3** | 64 | 1 | 4 | 128 | 263 | 0 | 0 | 105 | 1 | 0.2 | 2 | 1 | 7 | Absence |
| **4** | 74 | 0 | 2 | 120 | 269 | 0 | 2 | 121 | 1 | 0.2 | 1 | 1 | 3 | Absence |

```python
df.tail()
```

| | Age | Sex | Chest pain type | BP | Cholesterol | FBS over 120 | EKG results | Max HR | Exercise angina | ST depression | Slope of ST | Number of vessels fluro | Thallium | Heart Disease |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **265** | 52 | 1 | 3 | 172 | 199 | 1 | 0 | 162 | 0 | 0.5 | 1 | 0 | 7 | Absence |
| **266** | 44 | 1 | 2 | 120 | 263 | 0 | 0 | 173 | 0 | 0.0 | 1 | 0 | 7 | Absence |
| **267** | 56 | 0 | 2 | 140 | 294 | 0 | 2 | 153 | 0 | 1.3 | 2 | 0 | 3 | Absence |
| **268** | 57 | 1 | 4 | 140 | 192 | 0 | 0 | 148 | 0 | 0.4 | 2 | 0 | 6 | Absence |
| **269** | 67 | 1 | 4 | 160 | 286 | 0 | 2 | 108 | 1 | 1.5 | 2 | 3 | 3 | Presence |

```python
df.describe()
```

| | Age | Sex | Chest pain type | BP | Cholesterol | FBS over 120 | EKG results | Max HR | Exercise angina | ST depression | Slope of ST | Number of vessels fluro | Thallium |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **count** | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.000000 | 270.00000 | 270.000000 | 270.000000 | 270.000000 |
| **mean** | 54.433333 | 0.677778 | 3.174074 | 131.344444 | 249.659259 | 0.148148 | 1.022222 | 149.677778 | 0.329630 | 1.05000 | 1.585185 | 0.670370 | 4.696296 |
| **std** | 9.109067 | 0.468195 | 0.950090 | 17.861608 | 51.686237 | 0.355906 | 0.997891 | 23.165717 | 0.470952 | 1.14521 | 0.614390 | 0.943896 | 1.940659 |
| **min** | 29.000000 | 0.000000 | 1.000000 | 94.000000 | 126.000000 | 0.000000 | 0.000000 | 71.000000 | 0.000000 | 0.00000 | 1.000000 | 0.000000 | 3.000000 |
| **25%** | 48.000000 | 0.000000 | 3.000000 | 120.000000 | 213.000000 | 0.000000 | 0.000000 | 133.000000 | 0.000000 | 0.00000 | 1.000000 | 0.000000 | 3.000000 |
| **50%** | 55.000000 | 1.000000 | 3.000000 | 130.000000 | 245.000000 | 0.000000 | 2.000000 | 153.500000 | 0.000000 | 0.80000 | 2.000000 | 0.000000 | 3.000000 |
| **75%** | 61.000000 | 1.000000 | 4.000000 | 140.000000 | 280.000000 | 0.000000 | 2.000000 | 166.000000 | 1.000000 | 1.60000 | 2.000000 | 1.000000 | 7.000000 |
| **max** | 77.000000 | 1.000000 | 4.000000 | 200.000000 | 564.000000 | 1.000000 | 2.000000 | 202.000000 | 1.000000 | 6.20000 | 3.000000 | 3.000000 | 7.000000 |

```python
#count : Geçerli (NaN olmayan) değerlerin sayısı
#mean  : Ortalama değer
#std   : Standart sapma
#min   : Minimum değer
#25%   : İlk çeyrek (Q1)
#50%   : Medyan (Q2)
#75%   : Üçüncü çeyrek (Q3)
#max   : Maksimum değer
```

```python
df.info()
```

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 270 entries, 0 to 269
Data columns (total 14 columns):
 #   Column                   Non-Null Count  Dtype  
---  ------                   --------------  -----  
 0   Age                      270 non-null    int64  
 1   Sex                      270 non-null    int64  
 2   Chest pain type          270 non-null    int64  
 3   BP                       270 non-null    int64  
 4   Cholesterol              270 non-null    int64  
 5   FBS over 120             270 non-null    int64  
 6   EKG results              270 non-null    int64  
 7   Max HR                   270 non-null    int64  
 8   Exercise angina          270 non-null    int64  
 9   ST depression            270 non-null    float64
 10  Slope of ST              270 non-null    int64  
 11  Number of vessels fluro  270 non-null    int64  
 12  Thallium                 270 non-null    int64  
 13  Heart Disease            270 non-null    object 
dtypes: float64(1), int64(12), object(1)
memory usage: 29.7+ KB
```

```python
df.isnull().sum()
```

```text
Age                        0
Sex                        0
Chest pain type            0
BP                         0
Cholesterol                0
FBS over 120               0
EKG results                0
Max HR                     0
Exercise angina            0
ST depression              0
Slope of ST                0
Number of vessels fluro    0
Thallium                   0
Heart Disease              0
dtype: int64
```

```python
df.shape
```

```text
(270, 14)
```

```python
df.columns
```

```text
Index(['Age', 'Sex', 'Chest pain type', 'BP', 'Cholesterol', 'FBS over 120',
       'EKG results', 'Max HR', 'Exercise angina', 'ST depression',
       'Slope of ST', 'Number of vessels fluro', 'Thallium', 'Heart Disease'],
      dtype='object')
```

```python
df.corr(numeric_only=True)
```

| | Age | Sex | Chest pain type | BP | Cholesterol | FBS over 120 | EKG results | Max HR | Exercise angina | ST depression | Slope of ST | Number of vessels fluro | Thallium |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Age** | 1.000000 | -0.094401 | 0.096920 | 0.273053 | 0.220056 | 0.123458 | 0.128171 | -0.402215 | 0.098297 | 0.194234 | 0.159774 | 0.356081 | 0.106100 |
| **Sex** | -0.094401 | 1.000000 | 0.034636 | -0.062693 | -0.201647 | 0.042140 | 0.039253 | -0.076101 | 0.180022 | 0.097412 | 0.050545 | 0.086830 | 0.391046 |
| **Chest pain type** | 0.096920 | 0.034636 | 1.000000 | -0.043196 | 0.090465 | -0.098537 | 0.074325 | -0.317682 | 0.353160 | 0.167244 | 0.136900 | 0.225890 | 0.262659 |
| **BP** | 0.273053 | -0.062693 | -0.043196 | 1.000000 | 0.173019 | 0.155681 | 0.116157 | -0.039136 | 0.082793 | 0.222800 | 0.142472 | 0.085697 | 0.132045 |
| **Cholesterol** | 0.220056 | -0.201647 | 0.090465 | 0.173019 | 1.000000 | 0.025186 | 0.167652 | -0.018739 | 0.078243 | 0.027709 | -0.005755 | 0.126541 | 0.028836 |
| **FBS over 120** | 0.123458 | 0.042140 | -0.098537 | 0.155681 | 0.025186 | 1.000000 | 0.053499 | 0.022494 | -0.004107 | -0.025538 | 0.044076 | 0.123774 | 0.049237 |
| **EKG results** | 0.128171 | 0.039253 | 0.074325 | 0.116157 | 0.167652 | 0.053499 | 1.000000 | -0.074628 | 0.095098 | 0.120034 | 0.160614 | 0.114368 | 0.007337 |
| **Max HR** | -0.402215 | -0.076101 | -0.317682 | -0.039136 | -0.018739 | 0.022494 | -0.074628 | 1.000000 | -0.380719 | -0.349045 | -0.386847 | -0.265333 | -0.253397 |
| **Exercise angina** | 0.098297 | 0.180022 | 0.353160 | 0.082793 | 0.078243 | -0.004107 | 0.095098 | -0.380719 | 1.000000 | 0.274672 | 0.255908 | 0.153347 | 0.321449 |
| **ST depression** | 0.194234 | 0.097412 | 0.167244 | 0.222800 | 0.027709 | -0.025538 | 0.120034 | -0.349045 | 0.274672 | 1.000000 | 0.609712 | 0.255005 | 0.324333 |
| **Slope of ST** | 0.159774 | 0.050545 | 0.136900 | 0.142472 | -0.005755 | 0.044076 | 0.160614 | -0.386847 | 0.255908 | 0.609712 | 1.000000 | 0.109498 | 0.283678 |
| **Number of vessels fluro** | 0.356081 | 0.086830 | 0.225890 | 0.085697 | 0.126541 | 0.123774 | 0.114368 | -0.265333 | 0.153347 | 0.255005 | 0.109498 | 1.000000 | 0.255648 |
| **Thallium** | 0.106100 | 0.391046 | 0.262659 | 0.132045 | 0.028836 | 0.049237 | 0.007337 | -0.253397 | 0.321449 | 0.324333 | 0.283678 | 0.255648 | 1.000000 |

```python
plt.figure(figsize=(20,10))
sns.heatmap(df.corr(numeric_only=True), annot=True);
```

![png](output_17_0.png)

```python
plt.figure(figsize=(7, 5))
sns.countplot(x='Heart Disease', data=df, palette='viridis')
plt.title('Distribution of Heart Disease---Kalp Hastalığı Dağılımı')
plt.xlabel('Medical Condition---Hastalık Durumu')
plt.ylabel('Number of Persons---Kişi Sayısı')
plt.show()
```

![png](output_18_0.png)

```python
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', hue='Heart Disease', kde=True, element="step", palette='magma')
plt.title('Disease Distribution by Age Group---Yaş Gruplarına Göre Hastalık Dağılımı')
plt.xlabel('Age---Yaş')
plt.ylabel('Frequency---Sıklık')
plt.show()
```

![png](output_19_0.png)

```python
plt.figure(figsize=(8, 6))
sns.boxplot(x='Heart Disease', y='Max HR', data=df, palette='Set2')
plt.title('Maximum Heart Rate Variation According to Disease Status---Hastalık Durumuna Göre Maksimum Nabız Değişimi')
plt.xlabel('Heart Disease---Kalp Hastalığı')
plt.ylabel('Maximum Heart Rate (Max HR)---Maksimum Nabız')
plt.show()
```

![png](output_20_0.png)

```python
plt.figure(figsize=(10, 6))
sns.scatterplot(x='BP', y='Cholesterol', hue='Heart Disease', style='Heart Disease', data=df, s=80)
plt.title('The Relationship Between Blood Pressure and Cholesterol---Kan Basıncı ve Kolesterol Arasındaki İlişki')
plt.xlabel('Blood Pressure (BP)---Kan Basıncı')
plt.ylabel('Cholesterol---Kolesterol')
plt.legend(title='Disease--Hastalık')
plt.show()
```

![png](output_21_0.png)

```python
import matplotlib.pyplot as plt


gender_counts = df['Sex'].value_counts()
labels = ['Man---Erkek', 'Women---Kadın']

plt.figure(figsize=(7, 7))
plt.pie(gender_counts, labels=labels, autopct='%1.1f%%', startangle=140, colors=['#3498db', '#e74c3c'])
plt.title('Gender Distribution---Cinsiyet Dağılımı')
plt.show()
```

![png](output_22_0.png)

```python
sick_people = df[df['Heart Disease'] == 'Presence']
gender_in_sick = sick_people['Sex'].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(gender_in_sick, labels=['Erkek', 'Kadın'], autopct='%1.1f%%', colors=['skyblue', 'lightpink'], explode=(0.1, 0))
plt.title('Gender Distribution of Individuals with Heart Disease---Kalp Hastalığı Görülen Kişilerin Cinsiyet Dağılımı')
plt.show()
```

![png](output_23_0.png)

### Modelling---Modelleme

```python
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
```

```python
x = df.drop("Heart Disease", axis=1)
y = df["Heart Disease"]
```

```python
y = y.map({"Presence": 1, "Absence": 0})
```

```python
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
```

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled  = scaler.transform(x_test)
```

```python
model = LogisticRegression(max_iter=1000)
model.fit(x_train_scaled, y_train)

y_pred = model.predict(x_test_scaled)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

```text
[[24  6]
 [ 2 22]]
              precision    recall  f1-score   support

           0       0.92      0.80      0.86        30
           1       0.79      0.92      0.85        24

    accuracy                           0.85        54
   macro avg       0.85      0.86      0.85        54
weighted avg       0.86      0.85      0.85        54
```

```python
importances = model.coef_[0]
feature_names = x.columns


feature_importance_df = pd.DataFrame({'Özellik': feature_names, 'Önem': importances})
feature_importance_df['Mutlak_Önem'] = feature_importance_df['Önem'].abs()
feature_importance_df = feature_importance_df.sort_values(by='Mutlak_Önem', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Mutlak_Önem', y='Özellik', data=feature_importance_df, palette='coolwarm')
plt.title('LogisticRegression')
plt.xlabel('Coefficient Value (Impact Power)---Katsayı Değeri (Etki Gücü)')
plt.ylabel('Clinical Features---Klinik Özellikler')
plt.show()
```

![png](output_31_0.png)

```python
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42
)

rf.fit(x_train, y_train)

y_pred = rf.predict(x_test)

print(classification_report(y_test, y_pred))
```

```text
              precision    recall  f1-score   support

           0       0.86      0.83      0.85        30
           1       0.80      0.83      0.82        24

    accuracy                           0.83        54
   macro avg       0.83      0.83      0.83        54
  weighted avg       0.83      0.83      0.83        54
```

```python
importances = rf.feature_importances_
feature_names = x.columns 
feature_importance_df = pd.DataFrame({'Özellik': feature_names, 'Önem': importances})

feature_importance_df = feature_importance_df.sort_values(by='Önem', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Önem', y='Özellik', data=feature_importance_df, palette='viridis')
plt.title('The Most Important Factors in Predicting Heart Disease---Random Forest--- Kalp Hastalığı Tahmininde En Önemli Faktörler')
plt.xlabel('Variable Importance Score---Değişken Önem Skoru')
plt.ylabel('Clinical Features---Klinik Özellikler')
plt.show()
```

![png](output_33_0.png)
