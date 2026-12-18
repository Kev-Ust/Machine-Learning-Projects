```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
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

    /kaggle/input/students-score-dataset-linear-regression/student_scores.csv
    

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




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hours</th>
      <th>Scores</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2.5</td>
      <td>21</td>
    </tr>
    <tr>
      <th>1</th>
      <td>5.1</td>
      <td>47</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3.2</td>
      <td>27</td>
    </tr>
    <tr>
      <th>3</th>
      <td>8.5</td>
      <td>75</td>
    </tr>
    <tr>
      <th>4</th>
      <td>3.5</td>
      <td>30</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.tail()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hours</th>
      <th>Scores</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>20</th>
      <td>2.7</td>
      <td>30</td>
    </tr>
    <tr>
      <th>21</th>
      <td>4.8</td>
      <td>54</td>
    </tr>
    <tr>
      <th>22</th>
      <td>3.8</td>
      <td>35</td>
    </tr>
    <tr>
      <th>23</th>
      <td>6.9</td>
      <td>76</td>
    </tr>
    <tr>
      <th>24</th>
      <td>7.8</td>
      <td>86</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hours</th>
      <th>Scores</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>25.000000</td>
      <td>25.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>5.012000</td>
      <td>51.480000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>2.525094</td>
      <td>25.286887</td>
    </tr>
    <tr>
      <th>min</th>
      <td>1.100000</td>
      <td>17.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>2.700000</td>
      <td>30.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>4.800000</td>
      <td>47.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>7.400000</td>
      <td>75.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.200000</td>
      <td>95.000000</td>
    </tr>
  </tbody>
</table>
</div>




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

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 25 entries, 0 to 24
    Data columns (total 2 columns):
     #   Column  Non-Null Count  Dtype  
    ---  ------  --------------  -----  
     0   Hours   25 non-null     float64
     1   Scores  25 non-null     int64  
    dtypes: float64(1), int64(1)
    memory usage: 532.0 bytes
    


```python
df.isnull().sum()
```




    Hours     0
    Scores    0
    dtype: int64




```python
df.shape
```




    (25, 2)




```python
df.corr(numeric_only=True)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Hours</th>
      <th>Scores</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Hours</th>
      <td>1.000000</td>
      <td>0.976191</td>
    </tr>
    <tr>
      <th>Scores</th>
      <td>0.976191</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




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




    0.9678055545167994




```python
mean_squared_error(y_test,tahmin)**.5
```




    4.352380006653288



### Prediction---Tahmin Yapma


```python
y_pred = lr.predict(x_test)

```

### Model Performance---Model Performansı


```python
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

```

    R2 Score: 0.9678055545167994
    RMSE: 4.352380006653288
    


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

    Estimated score for a student working 9.5 hours===9.5 saat çalışan bir öğrencinin tahmini puanı: 94.80663482122885
    


```python

```
