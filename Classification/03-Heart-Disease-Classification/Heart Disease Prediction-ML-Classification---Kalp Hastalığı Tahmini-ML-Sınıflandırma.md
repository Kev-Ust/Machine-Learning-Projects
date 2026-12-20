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

    /kaggle/input/heart-disease-prediction-dataset/Heart_Disease_Prediction.csv
    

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
      <th>Age</th>
      <th>Sex</th>
      <th>Chest pain type</th>
      <th>BP</th>
      <th>Cholesterol</th>
      <th>FBS over 120</th>
      <th>EKG results</th>
      <th>Max HR</th>
      <th>Exercise angina</th>
      <th>ST depression</th>
      <th>Slope of ST</th>
      <th>Number of vessels fluro</th>
      <th>Thallium</th>
      <th>Heart Disease</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>70</td>
      <td>1</td>
      <td>4</td>
      <td>130</td>
      <td>322</td>
      <td>0</td>
      <td>2</td>
      <td>109</td>
      <td>0</td>
      <td>2.4</td>
      <td>2</td>
      <td>3</td>
      <td>3</td>
      <td>Presence</td>
    </tr>
    <tr>
      <th>1</th>
      <td>67</td>
      <td>0</td>
      <td>3</td>
      <td>115</td>
      <td>564</td>
      <td>0</td>
      <td>2</td>
      <td>160</td>
      <td>0</td>
      <td>1.6</td>
      <td>2</td>
      <td>0</td>
      <td>7</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>2</th>
      <td>57</td>
      <td>1</td>
      <td>2</td>
      <td>124</td>
      <td>261</td>
      <td>0</td>
      <td>0</td>
      <td>141</td>
      <td>0</td>
      <td>0.3</td>
      <td>1</td>
      <td>0</td>
      <td>7</td>
      <td>Presence</td>
    </tr>
    <tr>
      <th>3</th>
      <td>64</td>
      <td>1</td>
      <td>4</td>
      <td>128</td>
      <td>263</td>
      <td>0</td>
      <td>0</td>
      <td>105</td>
      <td>1</td>
      <td>0.2</td>
      <td>2</td>
      <td>1</td>
      <td>7</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>4</th>
      <td>74</td>
      <td>0</td>
      <td>2</td>
      <td>120</td>
      <td>269</td>
      <td>0</td>
      <td>2</td>
      <td>121</td>
      <td>1</td>
      <td>0.2</td>
      <td>1</td>
      <td>1</td>
      <td>3</td>
      <td>Absence</td>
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
      <th>Age</th>
      <th>Sex</th>
      <th>Chest pain type</th>
      <th>BP</th>
      <th>Cholesterol</th>
      <th>FBS over 120</th>
      <th>EKG results</th>
      <th>Max HR</th>
      <th>Exercise angina</th>
      <th>ST depression</th>
      <th>Slope of ST</th>
      <th>Number of vessels fluro</th>
      <th>Thallium</th>
      <th>Heart Disease</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>265</th>
      <td>52</td>
      <td>1</td>
      <td>3</td>
      <td>172</td>
      <td>199</td>
      <td>1</td>
      <td>0</td>
      <td>162</td>
      <td>0</td>
      <td>0.5</td>
      <td>1</td>
      <td>0</td>
      <td>7</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>266</th>
      <td>44</td>
      <td>1</td>
      <td>2</td>
      <td>120</td>
      <td>263</td>
      <td>0</td>
      <td>0</td>
      <td>173</td>
      <td>0</td>
      <td>0.0</td>
      <td>1</td>
      <td>0</td>
      <td>7</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>267</th>
      <td>56</td>
      <td>0</td>
      <td>2</td>
      <td>140</td>
      <td>294</td>
      <td>0</td>
      <td>2</td>
      <td>153</td>
      <td>0</td>
      <td>1.3</td>
      <td>2</td>
      <td>0</td>
      <td>3</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>268</th>
      <td>57</td>
      <td>1</td>
      <td>4</td>
      <td>140</td>
      <td>192</td>
      <td>0</td>
      <td>0</td>
      <td>148</td>
      <td>0</td>
      <td>0.4</td>
      <td>2</td>
      <td>0</td>
      <td>6</td>
      <td>Absence</td>
    </tr>
    <tr>
      <th>269</th>
      <td>67</td>
      <td>1</td>
      <td>4</td>
      <td>160</td>
      <td>286</td>
      <td>0</td>
      <td>2</td>
      <td>108</td>
      <td>1</td>
      <td>1.5</td>
      <td>2</td>
      <td>3</td>
      <td>3</td>
      <td>Presence</td>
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
      <th>Age</th>
      <th>Sex</th>
      <th>Chest pain type</th>
      <th>BP</th>
      <th>Cholesterol</th>
      <th>FBS over 120</th>
      <th>EKG results</th>
      <th>Max HR</th>
      <th>Exercise angina</th>
      <th>ST depression</th>
      <th>Slope of ST</th>
      <th>Number of vessels fluro</th>
      <th>Thallium</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.00000</td>
      <td>270.000000</td>
      <td>270.000000</td>
      <td>270.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>54.433333</td>
      <td>0.677778</td>
      <td>3.174074</td>
      <td>131.344444</td>
      <td>249.659259</td>
      <td>0.148148</td>
      <td>1.022222</td>
      <td>149.677778</td>
      <td>0.329630</td>
      <td>1.05000</td>
      <td>1.585185</td>
      <td>0.670370</td>
      <td>4.696296</td>
    </tr>
    <tr>
      <th>std</th>
      <td>9.109067</td>
      <td>0.468195</td>
      <td>0.950090</td>
      <td>17.861608</td>
      <td>51.686237</td>
      <td>0.355906</td>
      <td>0.997891</td>
      <td>23.165717</td>
      <td>0.470952</td>
      <td>1.14521</td>
      <td>0.614390</td>
      <td>0.943896</td>
      <td>1.940659</td>
    </tr>
    <tr>
      <th>min</th>
      <td>29.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>94.000000</td>
      <td>126.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>71.000000</td>
      <td>0.000000</td>
      <td>0.00000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>3.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>48.000000</td>
      <td>0.000000</td>
      <td>3.000000</td>
      <td>120.000000</td>
      <td>213.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>133.000000</td>
      <td>0.000000</td>
      <td>0.00000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>3.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>55.000000</td>
      <td>1.000000</td>
      <td>3.000000</td>
      <td>130.000000</td>
      <td>245.000000</td>
      <td>0.000000</td>
      <td>2.000000</td>
      <td>153.500000</td>
      <td>0.000000</td>
      <td>0.80000</td>
      <td>2.000000</td>
      <td>0.000000</td>
      <td>3.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>61.000000</td>
      <td>1.000000</td>
      <td>4.000000</td>
      <td>140.000000</td>
      <td>280.000000</td>
      <td>0.000000</td>
      <td>2.000000</td>
      <td>166.000000</td>
      <td>1.000000</td>
      <td>1.60000</td>
      <td>2.000000</td>
      <td>1.000000</td>
      <td>7.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>77.000000</td>
      <td>1.000000</td>
      <td>4.000000</td>
      <td>200.000000</td>
      <td>564.000000</td>
      <td>1.000000</td>
      <td>2.000000</td>
      <td>202.000000</td>
      <td>1.000000</td>
      <td>6.20000</td>
      <td>3.000000</td>
      <td>3.000000</td>
      <td>7.000000</td>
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
    


```python
df.isnull().sum()
```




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




```python
df.shape
```




    (270, 14)




```python
df.columns
```




    Index(['Age', 'Sex', 'Chest pain type', 'BP', 'Cholesterol', 'FBS over 120',
           'EKG results', 'Max HR', 'Exercise angina', 'ST depression',
           'Slope of ST', 'Number of vessels fluro', 'Thallium', 'Heart Disease'],
          dtype='object')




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
      <th>Age</th>
      <th>Sex</th>
      <th>Chest pain type</th>
      <th>BP</th>
      <th>Cholesterol</th>
      <th>FBS over 120</th>
      <th>EKG results</th>
      <th>Max HR</th>
      <th>Exercise angina</th>
      <th>ST depression</th>
      <th>Slope of ST</th>
      <th>Number of vessels fluro</th>
      <th>Thallium</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Age</th>
      <td>1.000000</td>
      <td>-0.094401</td>
      <td>0.096920</td>
      <td>0.273053</td>
      <td>0.220056</td>
      <td>0.123458</td>
      <td>0.128171</td>
      <td>-0.402215</td>
      <td>0.098297</td>
      <td>0.194234</td>
      <td>0.159774</td>
      <td>0.356081</td>
      <td>0.106100</td>
    </tr>
    <tr>
      <th>Sex</th>
      <td>-0.094401</td>
      <td>1.000000</td>
      <td>0.034636</td>
      <td>-0.062693</td>
      <td>-0.201647</td>
      <td>0.042140</td>
      <td>0.039253</td>
      <td>-0.076101</td>
      <td>0.180022</td>
      <td>0.097412</td>
      <td>0.050545</td>
      <td>0.086830</td>
      <td>0.391046</td>
    </tr>
    <tr>
      <th>Chest pain type</th>
      <td>0.096920</td>
      <td>0.034636</td>
      <td>1.000000</td>
      <td>-0.043196</td>
      <td>0.090465</td>
      <td>-0.098537</td>
      <td>0.074325</td>
      <td>-0.317682</td>
      <td>0.353160</td>
      <td>0.167244</td>
      <td>0.136900</td>
      <td>0.225890</td>
      <td>0.262659</td>
    </tr>
    <tr>
      <th>BP</th>
      <td>0.273053</td>
      <td>-0.062693</td>
      <td>-0.043196</td>
      <td>1.000000</td>
      <td>0.173019</td>
      <td>0.155681</td>
      <td>0.116157</td>
      <td>-0.039136</td>
      <td>0.082793</td>
      <td>0.222800</td>
      <td>0.142472</td>
      <td>0.085697</td>
      <td>0.132045</td>
    </tr>
    <tr>
      <th>Cholesterol</th>
      <td>0.220056</td>
      <td>-0.201647</td>
      <td>0.090465</td>
      <td>0.173019</td>
      <td>1.000000</td>
      <td>0.025186</td>
      <td>0.167652</td>
      <td>-0.018739</td>
      <td>0.078243</td>
      <td>0.027709</td>
      <td>-0.005755</td>
      <td>0.126541</td>
      <td>0.028836</td>
    </tr>
    <tr>
      <th>FBS over 120</th>
      <td>0.123458</td>
      <td>0.042140</td>
      <td>-0.098537</td>
      <td>0.155681</td>
      <td>0.025186</td>
      <td>1.000000</td>
      <td>0.053499</td>
      <td>0.022494</td>
      <td>-0.004107</td>
      <td>-0.025538</td>
      <td>0.044076</td>
      <td>0.123774</td>
      <td>0.049237</td>
    </tr>
    <tr>
      <th>EKG results</th>
      <td>0.128171</td>
      <td>0.039253</td>
      <td>0.074325</td>
      <td>0.116157</td>
      <td>0.167652</td>
      <td>0.053499</td>
      <td>1.000000</td>
      <td>-0.074628</td>
      <td>0.095098</td>
      <td>0.120034</td>
      <td>0.160614</td>
      <td>0.114368</td>
      <td>0.007337</td>
    </tr>
    <tr>
      <th>Max HR</th>
      <td>-0.402215</td>
      <td>-0.076101</td>
      <td>-0.317682</td>
      <td>-0.039136</td>
      <td>-0.018739</td>
      <td>0.022494</td>
      <td>-0.074628</td>
      <td>1.000000</td>
      <td>-0.380719</td>
      <td>-0.349045</td>
      <td>-0.386847</td>
      <td>-0.265333</td>
      <td>-0.253397</td>
    </tr>
    <tr>
      <th>Exercise angina</th>
      <td>0.098297</td>
      <td>0.180022</td>
      <td>0.353160</td>
      <td>0.082793</td>
      <td>0.078243</td>
      <td>-0.004107</td>
      <td>0.095098</td>
      <td>-0.380719</td>
      <td>1.000000</td>
      <td>0.274672</td>
      <td>0.255908</td>
      <td>0.153347</td>
      <td>0.321449</td>
    </tr>
    <tr>
      <th>ST depression</th>
      <td>0.194234</td>
      <td>0.097412</td>
      <td>0.167244</td>
      <td>0.222800</td>
      <td>0.027709</td>
      <td>-0.025538</td>
      <td>0.120034</td>
      <td>-0.349045</td>
      <td>0.274672</td>
      <td>1.000000</td>
      <td>0.609712</td>
      <td>0.255005</td>
      <td>0.324333</td>
    </tr>
    <tr>
      <th>Slope of ST</th>
      <td>0.159774</td>
      <td>0.050545</td>
      <td>0.136900</td>
      <td>0.142472</td>
      <td>-0.005755</td>
      <td>0.044076</td>
      <td>0.160614</td>
      <td>-0.386847</td>
      <td>0.255908</td>
      <td>0.609712</td>
      <td>1.000000</td>
      <td>0.109498</td>
      <td>0.283678</td>
    </tr>
    <tr>
      <th>Number of vessels fluro</th>
      <td>0.356081</td>
      <td>0.086830</td>
      <td>0.225890</td>
      <td>0.085697</td>
      <td>0.126541</td>
      <td>0.123774</td>
      <td>0.114368</td>
      <td>-0.265333</td>
      <td>0.153347</td>
      <td>0.255005</td>
      <td>0.109498</td>
      <td>1.000000</td>
      <td>0.255648</td>
    </tr>
    <tr>
      <th>Thallium</th>
      <td>0.106100</td>
      <td>0.391046</td>
      <td>0.262659</td>
      <td>0.132045</td>
      <td>0.028836</td>
      <td>0.049237</td>
      <td>0.007337</td>
      <td>-0.253397</td>
      <td>0.321449</td>
      <td>0.324333</td>
      <td>0.283678</td>
      <td>0.255648</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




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

    [[24  6]
     [ 2 22]]
                  precision    recall  f1-score   support
    
               0       0.92      0.80      0.86        30
               1       0.79      0.92      0.85        24
    
        accuracy                           0.85        54
       macro avg       0.85      0.86      0.85        54
    weighted avg       0.86      0.85      0.85        54
    
    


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

                  precision    recall  f1-score   support
    
               0       0.86      0.83      0.85        30
               1       0.80      0.83      0.82        24
    
        accuracy                           0.83        54
       macro avg       0.83      0.83      0.83        54
    weighted avg       0.83      0.83      0.83        54
    
    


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
    



```python

```
