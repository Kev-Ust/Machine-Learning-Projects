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

    /kaggle/input/fish-species-sampling-weight-and-height-data/fish_data.csv
    

### Fish Species Sampling-Clustering

### Balık Türlerinin Örneklenmesi---Kümelenme

*The aim of this project is to conduct a Machine Learning study by grouping fish based on their physical characteristics (length, weight, and their ratios).*


```python
#Bu projenin amacı, balıkların fiziksel özelliklerini (boy, ağırlık ve bunların oranı) 
#kullanıp onları gruplandırarak bir Makine Öğrenmesi çalışmasıdır.
```


```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings("ignore")

```


```python
df = pd.read_csv('/kaggle/input/fish-species-sampling-weight-and-height-data/fish_data.csv')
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
      <th>species</th>
      <th>length</th>
      <th>weight</th>
      <th>w_l_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Anabas testudineus</td>
      <td>10.66</td>
      <td>3.45</td>
      <td>0.32</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Anabas testudineus</td>
      <td>6.91</td>
      <td>3.27</td>
      <td>0.47</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Anabas testudineus</td>
      <td>8.38</td>
      <td>3.46</td>
      <td>0.41</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Anabas testudineus</td>
      <td>7.57</td>
      <td>3.36</td>
      <td>0.44</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Anabas testudineus</td>
      <td>10.83</td>
      <td>3.38</td>
      <td>0.31</td>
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
      <th>species</th>
      <th>length</th>
      <th>weight</th>
      <th>w_l_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>4075</th>
      <td>Sillaginopsis panijus</td>
      <td>30.56</td>
      <td>6.12</td>
      <td>0.20</td>
    </tr>
    <tr>
      <th>4076</th>
      <td>Sillaginopsis panijus</td>
      <td>29.66</td>
      <td>6.11</td>
      <td>0.21</td>
    </tr>
    <tr>
      <th>4077</th>
      <td>Sillaginopsis panijus</td>
      <td>32.81</td>
      <td>6.25</td>
      <td>0.19</td>
    </tr>
    <tr>
      <th>4078</th>
      <td>Sillaginopsis panijus</td>
      <td>29.78</td>
      <td>6.11</td>
      <td>0.21</td>
    </tr>
    <tr>
      <th>4079</th>
      <td>Sillaginopsis panijus</td>
      <td>31.62</td>
      <td>6.14</td>
      <td>0.19</td>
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
      <th>length</th>
      <th>weight</th>
      <th>w_l_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>4080.000000</td>
      <td>4080.000000</td>
      <td>4080.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>17.353544</td>
      <td>3.739875</td>
      <td>0.252782</td>
    </tr>
    <tr>
      <th>std</th>
      <td>7.114684</td>
      <td>1.040365</td>
      <td>0.123046</td>
    </tr>
    <tr>
      <th>min</th>
      <td>6.360000</td>
      <td>2.050000</td>
      <td>0.080000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>11.327500</td>
      <td>3.070000</td>
      <td>0.170000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>17.350000</td>
      <td>3.310000</td>
      <td>0.190000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>22.585000</td>
      <td>4.100000</td>
      <td>0.340000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>33.860000</td>
      <td>6.290000</td>
      <td>0.640000</td>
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
    RangeIndex: 4080 entries, 0 to 4079
    Data columns (total 4 columns):
     #   Column     Non-Null Count  Dtype  
    ---  ------     --------------  -----  
     0   species    4080 non-null   object 
     1   length     4080 non-null   float64
     2   weight     4080 non-null   float64
     3   w_l_ratio  4080 non-null   float64
    dtypes: float64(3), object(1)
    memory usage: 127.6+ KB
    


```python
df.isnull().sum()
```




    species      0
    length       0
    weight       0
    w_l_ratio    0
    dtype: int64




```python
df.shape
```




    (4080, 4)




```python
df.columns
```




    Index(['species', 'length', 'weight', 'w_l_ratio'], dtype='object')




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
      <th>length</th>
      <th>weight</th>
      <th>w_l_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>length</th>
      <td>1.000000</td>
      <td>0.411584</td>
      <td>-0.738174</td>
    </tr>
    <tr>
      <th>weight</th>
      <td>0.411584</td>
      <td>1.000000</td>
      <td>0.245835</td>
    </tr>
    <tr>
      <th>w_l_ratio</th>
      <td>-0.738174</td>
      <td>0.245835</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(20,10))
sns.heatmap(df.corr(numeric_only=True), annot=True);
```


    
![png](output_16_0.png)
    



```python
df["species"].unique()
```




    array(['Anabas testudineus', 'Coilia dussumieri',
           'Otolithoides biauritus', 'Otolithoides pama', 'Pethia conchonius',
           'Polynemus paradiseus', 'Puntius lateristriga', 'Setipinna taty',
           'Sillaginopsis panijus'], dtype=object)




```python
df["species"].value_counts()

```




    species
    Setipinna taty            480
    Anabas testudineus        476
    Pethia conchonius         475
    Otolithoides biauritus    468
    Polynemus paradiseus      458
    Sillaginopsis panijus     455
    Otolithoides pama         435
    Puntius lateristriga      418
    Coilia dussumieri         415
    Name: count, dtype: int64




```python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='length', y='weight', hue='species', alpha=0.6)
plt.title('Length-Weight Distribution by Fish Species---Balık Türlerine Göre Boy-Ağırlık Dağılımı')
plt.xlabel('Length---Boy (cm)')
plt.ylabel('Weight---Ağırlık (g)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
```


    
![png](output_19_0.png)
    



```python
sns.pairplot(df, hue='species', diag_kind='kde', palette='bright')
plt.suptitle('Which Fish Species Based on Length, Weight, and Ratio ?---Boy, Kilo, Oran Özelliklerine Göre Hangi Balık Türüdür?', y=1.02)
plt.show()
```


    
![png](output_20_0.png)
    


### Feature Selection---Özellik Seçimi 



```python
# Kümeleme için feature seçimi
x = df[['length', 'weight', 'w_l_ratio']]
```


```python
#The data represents the physical morphology of fish species.

#length (cm) → Fish length

#weight (g) → Fish weight

#w_l_ratio → Weight / Length ratio


#Veri, balık türlerinin fiziksel morfolojisini temsil eder.

#length (cm) → Balığın boyu

#weight (g) → Balığın ağırlığı

#w_l_ratio → Ağırlık / Boy oranı


```

### Scaling---Ölçekleme 



```python
from sklearn.preprocessing import StandardScaler
```


```python
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)
```

### Silhouette Score


```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sil_scores = []

for k in range(2, 10):
    model = KMeans(n_clusters=k, random_state=42)  
    labels = model.fit_predict(x)
    
    score = silhouette_score(x, labels)
    sil_scores.append(score)
    
    print(f"k={k} → Silhouette Score: {score:.3f}")

```

    k=2 → Silhouette Score: 0.569
    k=3 → Silhouette Score: 0.633
    k=4 → Silhouette Score: 0.617
    k=5 → Silhouette Score: 0.621
    k=6 → Silhouette Score: 0.577
    k=7 → Silhouette Score: 0.552
    k=8 → Silhouette Score: 0.531
    k=9 → Silhouette Score: 0.515
    


```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


x = df[['length', 'weight', 'w_l_ratio']]



model = KMeans(n_clusters=9, init='k-means++', random_state=42)
df['kume_tahmini'] = model.fit_predict(x_scaled)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(df['length'], df['weight'], c=df['kume_tahmini'], cmap='viridis', alpha=0.6)
plt.title('Groups According to K-Means Estimation---K-Means Tahminine Göre Gruplar')
plt.xlabel('Length---Boy (cm)')
plt.ylabel('Weight---Ağırlık (g)')


plt.subplot(1, 2, 2)

sns.scatterplot(data=df, x='length', y='weight', hue='species', legend=False, alpha=0.6)
plt.title('Real Fish Species---Gerçek Balık Türleri')
plt.xlabel('Length---Boy (cm)')
plt.ylabel('Weight---Ağırlık (g)')

plt.tight_layout()
plt.show()
```


    
![png](output_29_0.png)
    


### Elbow Method - Dirsek Yöntemi

It is an heuristic method used to determine the number of clusters in a data set.

Bir veri setindeki küme sayısının belirlenmesinde kullanılan bir buluşsal yöntemdir.


```python
#wcss= within cluster sum of squares
wcss=[]
ss=[]
for i in range(2,10):
    model=KMeans(i)
    model=model.fit(x)
    tahmin=model.predict(x)
    ss1=silhouette_score(x,tahmin)
    ss.append(ss1)
    print(ss1)
    wcss.append(model.inertia_)
```

    0.5692013675664178
    0.6331967361469945
    0.6155837271193323
    0.621134834727409
    0.5772382259673137
    0.5501578415118007
    0.5313586165822984
    0.51556626978817
    


```python
plt.plot(range(2,10), wcss, marker='o')
plt.xlabel("Küme Sayısı")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

```


    
![png](output_32_0.png)
    



```python
from yellowbrick.cluster import KElbowVisualizer
```


```python
km=KMeans()
vis=KElbowVisualizer(km,k=(2,10))
vis.fit(x)
vis.show()
```


    
![png](output_34_0.png)
    





    <Axes: title={'center': 'Distortion Score Elbow for KMeans Clustering'}, xlabel='k', ylabel='distortion score'>



### Modelling---Modelleme

### KMeans


```python
from sklearn.cluster import KMeans
```


```python
model=KMeans(4)
```


```python
model=model.fit(x)
```


```python
tahmin=model.predict(x)
```


```python
tahmin
```




    array([0, 0, 0, ..., 2, 2, 2], dtype=int32)




```python
x['cluster']=tahmin
```


```python
kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(x_scaled)

df[['length', 'weight', 'w_l_ratio', 'cluster']].head(9)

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
      <th>length</th>
      <th>weight</th>
      <th>w_l_ratio</th>
      <th>cluster</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>10.66</td>
      <td>3.45</td>
      <td>0.32</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>6.91</td>
      <td>3.27</td>
      <td>0.47</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>8.38</td>
      <td>3.46</td>
      <td>0.41</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>7.57</td>
      <td>3.36</td>
      <td>0.44</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10.83</td>
      <td>3.38</td>
      <td>0.31</td>
      <td>1</td>
    </tr>
    <tr>
      <th>5</th>
      <td>9.35</td>
      <td>3.28</td>
      <td>0.35</td>
      <td>1</td>
    </tr>
    <tr>
      <th>6</th>
      <td>9.42</td>
      <td>3.33</td>
      <td>0.35</td>
      <td>1</td>
    </tr>
    <tr>
      <th>7</th>
      <td>7.92</td>
      <td>3.13</td>
      <td>0.39</td>
      <td>1</td>
    </tr>
    <tr>
      <th>8</th>
      <td>6.98</td>
      <td>3.16</td>
      <td>0.45</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.scatter(df['length'], df['weight'], c=df['cluster'], cmap='autumn')
plt.xlabel("Length---Boy")
plt.ylabel("Weight---Ağırlık")
plt.title(
    "Cluster Analysis of Fish Species Based on Length-Weight\n"
    
    "Boy-Ağırlık İlişkisi Üzerinden Balık Türlerinin Kümeleme Analizi"
)
plt.show()

```


    
![png](output_44_0.png)
    



```python

```
