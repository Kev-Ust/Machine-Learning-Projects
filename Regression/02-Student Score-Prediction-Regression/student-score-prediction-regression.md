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
/kaggle/input/students-score-dataset-linear-regression/student_scores.csv
```

### Students Score Dataset-Linear Regression
### Öğrenci Puan Veri Seti-Doğrusal Regresyon

*This project is a machine learning regression problem that examines the relationship between students' study time (hours) and their grades (scores).*

```python
#Bu proje, öğrencilerin ders çalışma süresi (Hours) ile aldıkları not (Scores)
#arasındaki ilişkiyi inceleyen bir makine öğrenmesi – regresyon problemidir.
```

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")
```

### EDA

```python
df = pd.read_csv('/kaggle/input/students-score-dataset-linear-regression/student_scores.csv')
```

```python
df.head()
```

| | Hours | Scores |
| :--- | :---: | :---: |
| **0** | 2.5 | 21 |
| **1** | 5.1 | 47 |
| **2** | 3.2 | 27 |
| **3** | 8.5 | 75 |
| **4** | 3.5 | 30 |

```python
df.tail()
```

| | Hours | Scores |
| :--- | :---: | :---: |
| **20** | 2.7 | 30 |
| **21** | 4.8 | 54 |
| **22** | 3.8 | 35 |
| **23** | 6.9 | 76 |
| **24** | 7.8 | 86 |

```python
df.describe()
```

| | Hours | Scores |
| :--- | :---: | :---: |
| **count** | 25.000000 | 25.000000 |
| **mean** | 5.012000 | 51.480000 |
| **std** | 2.525094 | 25.286887 |
| **min** | 1.100000 | 17.000000 |
| **25%** | 2.700000 | 30.000000 |
| **50%** | 4.800000 | 47.000000 |
| **75%** | 7.400000 | 75.000000 |
| **max** | 9.200000 | 95.000000 |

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
RangeIndex: 25 entries, 0 to 24
Data columns (total 2 columns):
 #   Column  Non-Null Count  Dtype  
---  ------  --------------  -----  
 0   Hours   25 non-null     float64
 1   Scores  25 non-null     int64  
dtypes: float64(1), int64(1)
memory usage: 532.0 bytes
```

```python
df.isnull().sum()
```

```text
Hours     0
Scores    0
dtype: int64
```

```python
df.shape
```

```text
(25, 2)
```

```python
df.corr(numeric_only=True)
```

| | Hours | Scores |
| :--- | :---: | :---: |
| **Hours** | 1.000000 | 0.976191 |
| **Scores** | 0.976191 | 1.000000 |

```python
plt.figure(figsize=(20,10))
sns.heatmap(df.corr(numeric_only=True), annot=True);
```

![png](output_15_0.png)

```python
plt.scatter(df['Hours'], df['Scores'])
plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Study Hours vs Scores===Çalışma Saatleri ve Puanlar")
plt.show()
```

![png](output_16_0.png)

```python
#If the points are moving upwards → there is a positive correlation.
#Noktalar yukarı doğru gidiyorsa → pozitif ilişki vardır.
```

### Defining x and y---x ve y Tanımlama

```python
x = df[['Hours']]   # independent variable=bağımsız değişken
y = df['Scores']    # target variable=hedef değişken
```

### Train – Test Division---Train – Test Bölme

```python
x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.2, random_state=42)
```

### Modelling--- Modelleme

```python
lr=LinearRegression()
```

```python
lr.fit(x_train,y_train)
```

```python
tahmin = lr.predict(x_test)
```

```python
r2_score(y_test,tahmin)
```

```text
0.9678055545167994
```

```python
mean_squared_error(y_test,tahmin)**.5
```

```text
4.352380006653288
```

### Prediction---Tahmin Yapma

```python
y_pred = lr.predict(x_test)
```

### Model Performance---Model Performansı

```python
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
```

```text
R2 Score: 0.9678055545167994
RMSE: 4.352380006653288
```

```python
plt.scatter(x, y, label="Actual Data")
plt.plot(x, lr.predict(x), color="red", label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Linear Regression Result === Doğrusal Regresyon Sonucu")
plt.legend()
plt.show()
```

![png](output_32_0.png)

```python
#Graph:
#Points → actual data
#Red line → the line the model learned
#Grafik:
#Noktalar → gerçek veriler
#Kırmızı çizgi → modelin öğrendiği doğru
```

### A New Value Estimate---Yeni Bir Değer Tahmini

```python
hours = [[9.5]]
predicted_score = lr.predict(hours)
print("Estimated score for a student working 9.5 hours===9.5 saat çalışan bir öğrencinin tahmini puanı:", predicted_score[0])
```

```text
Estimated score for a student working 9.5 hours===9.5 saat çalışan bir öğrencinin tahmini puanı: 94.80663482122885
```
