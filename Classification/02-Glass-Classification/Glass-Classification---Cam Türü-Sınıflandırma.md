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

    /kaggle/input/glass/glass.csv
    

### Glass Classification---Cam Türü Sınıflandırma

*The aim of this project is to predict the type of glass a sample belongs to by examining its chemical composition.*


```python
#Bu projede amaç, bir cam örneğinin 
#kimyasal bileşimine bakarak hangi cam türüne ait olduğunu tahmin etmektir.
```

ID number (1–214)
➝ Identity number

RI (Refractive Index)
➝ Refractive Index
It shows the change in the speed of light in glass.

Na (Sodium)
➝ Sodium
Sodium oxide content in glass (% weight)

Mg (Magnesium)
➝ Magnesium
Magnesium oxide content in glass

Al (Aluminum)
➝ Aluminum
Aluminum oxide content related to the durability of the glass

Si (Silicon)
➝ Silicon
Silicon dioxide content, the main component of glass

K (Potassium)
➝ Potassium
Potassium oxide content affecting the properties of the glass

Ca (Calcium)
➝ Calcium
Calcium oxide content that increases the hardness of the glass

Ba (Barium)
➝ Barium
Barium oxide content found in special types of glass

Fe (Iron)
➝ Iron

Types of Glass (Class Label – y)

1 Treated building glass (float glass)

2 Untreated building glass

3 Treated automotive glass

4 Untreated automotive glass glass (not in dataset)

5 Bottle/container glass

6 Tableware glass

7 Headlight glass (automotive headlamp)

Id number (1–214)
➝ Kimlik numarası

RI (Refractive Index)
➝ Kırılma İndisi
Işığın cam içindeki hızının değişimini gösterir.

Na (Sodium)
➝ Sodyum
Camdaki sodyum oksit oranı (% ağırlık)

Mg (Magnesium)
➝ Magnezyum
Camdaki magnezyum oksit oranı

Al (Aluminum)
➝ Alüminyum
Camın dayanıklılığıyla ilişkili alüminyum oksit oranı

Si (Silicon)
➝ Silisyum
Camın ana bileşeni olan silisyum dioksit oranı

K (Potassium)
➝ Potasyum
Camın özelliklerini etkileyen potasyum oksit oranı

Ca (Calcium)
➝ Kalsiyum
Camın sertliğini artıran kalsiyum oksit oranı

Ba (Barium)
➝ Baryum
Özel cam türlerinde bulunan baryum oksit oranı

Fe (Iron)
➝ Demir


Cam Türleri (Sınıf Etiketi – y)

1	  İşlenmiş bina camı (float glass)

2	  İşlenmemiş bina camı

3	  İşlenmiş araç camı

4	  İşlenmemiş araç camı (veri setinde yok)

5	  Kap / şişe camı

6	  Sofra camı

7	  Far camı (otomotiv headlamp)


```python
import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
```

### EDA


```python
df = pd.read_csv('/kaggle/input/glass/glass.csv')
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
      <th>RI</th>
      <th>Na</th>
      <th>Mg</th>
      <th>Al</th>
      <th>Si</th>
      <th>K</th>
      <th>Ca</th>
      <th>Ba</th>
      <th>Fe</th>
      <th>Type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.52101</td>
      <td>13.64</td>
      <td>4.49</td>
      <td>1.10</td>
      <td>71.78</td>
      <td>0.06</td>
      <td>8.75</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.51761</td>
      <td>13.89</td>
      <td>3.60</td>
      <td>1.36</td>
      <td>72.73</td>
      <td>0.48</td>
      <td>7.83</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.51618</td>
      <td>13.53</td>
      <td>3.55</td>
      <td>1.54</td>
      <td>72.99</td>
      <td>0.39</td>
      <td>7.78</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.51766</td>
      <td>13.21</td>
      <td>3.69</td>
      <td>1.29</td>
      <td>72.61</td>
      <td>0.57</td>
      <td>8.22</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.51742</td>
      <td>13.27</td>
      <td>3.62</td>
      <td>1.24</td>
      <td>73.08</td>
      <td>0.55</td>
      <td>8.07</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1</td>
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
      <th>RI</th>
      <th>Na</th>
      <th>Mg</th>
      <th>Al</th>
      <th>Si</th>
      <th>K</th>
      <th>Ca</th>
      <th>Ba</th>
      <th>Fe</th>
      <th>Type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>209</th>
      <td>1.51623</td>
      <td>14.14</td>
      <td>0.0</td>
      <td>2.88</td>
      <td>72.61</td>
      <td>0.08</td>
      <td>9.18</td>
      <td>1.06</td>
      <td>0.0</td>
      <td>7</td>
    </tr>
    <tr>
      <th>210</th>
      <td>1.51685</td>
      <td>14.92</td>
      <td>0.0</td>
      <td>1.99</td>
      <td>73.06</td>
      <td>0.00</td>
      <td>8.40</td>
      <td>1.59</td>
      <td>0.0</td>
      <td>7</td>
    </tr>
    <tr>
      <th>211</th>
      <td>1.52065</td>
      <td>14.36</td>
      <td>0.0</td>
      <td>2.02</td>
      <td>73.42</td>
      <td>0.00</td>
      <td>8.44</td>
      <td>1.64</td>
      <td>0.0</td>
      <td>7</td>
    </tr>
    <tr>
      <th>212</th>
      <td>1.51651</td>
      <td>14.38</td>
      <td>0.0</td>
      <td>1.94</td>
      <td>73.61</td>
      <td>0.00</td>
      <td>8.48</td>
      <td>1.57</td>
      <td>0.0</td>
      <td>7</td>
    </tr>
    <tr>
      <th>213</th>
      <td>1.51711</td>
      <td>14.23</td>
      <td>0.0</td>
      <td>2.08</td>
      <td>73.36</td>
      <td>0.00</td>
      <td>8.62</td>
      <td>1.67</td>
      <td>0.0</td>
      <td>7</td>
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
      <th>RI</th>
      <th>Na</th>
      <th>Mg</th>
      <th>Al</th>
      <th>Si</th>
      <th>K</th>
      <th>Ca</th>
      <th>Ba</th>
      <th>Fe</th>
      <th>Type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
      <td>214.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>1.518365</td>
      <td>13.407850</td>
      <td>2.684533</td>
      <td>1.444907</td>
      <td>72.650935</td>
      <td>0.497056</td>
      <td>8.956963</td>
      <td>0.175047</td>
      <td>0.057009</td>
      <td>2.780374</td>
    </tr>
    <tr>
      <th>std</th>
      <td>0.003037</td>
      <td>0.816604</td>
      <td>1.442408</td>
      <td>0.499270</td>
      <td>0.774546</td>
      <td>0.652192</td>
      <td>1.423153</td>
      <td>0.497219</td>
      <td>0.097439</td>
      <td>2.103739</td>
    </tr>
    <tr>
      <th>min</th>
      <td>1.511150</td>
      <td>10.730000</td>
      <td>0.000000</td>
      <td>0.290000</td>
      <td>69.810000</td>
      <td>0.000000</td>
      <td>5.430000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>1.516522</td>
      <td>12.907500</td>
      <td>2.115000</td>
      <td>1.190000</td>
      <td>72.280000</td>
      <td>0.122500</td>
      <td>8.240000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>1.517680</td>
      <td>13.300000</td>
      <td>3.480000</td>
      <td>1.360000</td>
      <td>72.790000</td>
      <td>0.555000</td>
      <td>8.600000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>2.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>1.519157</td>
      <td>13.825000</td>
      <td>3.600000</td>
      <td>1.630000</td>
      <td>73.087500</td>
      <td>0.610000</td>
      <td>9.172500</td>
      <td>0.000000</td>
      <td>0.100000</td>
      <td>3.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>1.533930</td>
      <td>17.380000</td>
      <td>4.490000</td>
      <td>3.500000</td>
      <td>75.410000</td>
      <td>6.210000</td>
      <td>16.190000</td>
      <td>3.150000</td>
      <td>0.510000</td>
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
    RangeIndex: 214 entries, 0 to 213
    Data columns (total 10 columns):
     #   Column  Non-Null Count  Dtype  
    ---  ------  --------------  -----  
     0   RI      214 non-null    float64
     1   Na      214 non-null    float64
     2   Mg      214 non-null    float64
     3   Al      214 non-null    float64
     4   Si      214 non-null    float64
     5   K       214 non-null    float64
     6   Ca      214 non-null    float64
     7   Ba      214 non-null    float64
     8   Fe      214 non-null    float64
     9   Type    214 non-null    int64  
    dtypes: float64(9), int64(1)
    memory usage: 16.8 KB
    


```python
df.isnull().sum()
```




    RI      0
    Na      0
    Mg      0
    Al      0
    Si      0
    K       0
    Ca      0
    Ba      0
    Fe      0
    Type    0
    dtype: int64




```python
df.shape
```




    (214, 10)




```python
df.columns
```




    Index(['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type'], dtype='object')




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
      <th>RI</th>
      <th>Na</th>
      <th>Mg</th>
      <th>Al</th>
      <th>Si</th>
      <th>K</th>
      <th>Ca</th>
      <th>Ba</th>
      <th>Fe</th>
      <th>Type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>RI</th>
      <td>1.000000</td>
      <td>-0.191885</td>
      <td>-0.122274</td>
      <td>-0.407326</td>
      <td>-0.542052</td>
      <td>-0.289833</td>
      <td>0.810403</td>
      <td>-0.000386</td>
      <td>0.143010</td>
      <td>-0.164237</td>
    </tr>
    <tr>
      <th>Na</th>
      <td>-0.191885</td>
      <td>1.000000</td>
      <td>-0.273732</td>
      <td>0.156794</td>
      <td>-0.069809</td>
      <td>-0.266087</td>
      <td>-0.275442</td>
      <td>0.326603</td>
      <td>-0.241346</td>
      <td>0.502898</td>
    </tr>
    <tr>
      <th>Mg</th>
      <td>-0.122274</td>
      <td>-0.273732</td>
      <td>1.000000</td>
      <td>-0.481799</td>
      <td>-0.165927</td>
      <td>0.005396</td>
      <td>-0.443750</td>
      <td>-0.492262</td>
      <td>0.083060</td>
      <td>-0.744993</td>
    </tr>
    <tr>
      <th>Al</th>
      <td>-0.407326</td>
      <td>0.156794</td>
      <td>-0.481799</td>
      <td>1.000000</td>
      <td>-0.005524</td>
      <td>0.325958</td>
      <td>-0.259592</td>
      <td>0.479404</td>
      <td>-0.074402</td>
      <td>0.598829</td>
    </tr>
    <tr>
      <th>Si</th>
      <td>-0.542052</td>
      <td>-0.069809</td>
      <td>-0.165927</td>
      <td>-0.005524</td>
      <td>1.000000</td>
      <td>-0.193331</td>
      <td>-0.208732</td>
      <td>-0.102151</td>
      <td>-0.094201</td>
      <td>0.151565</td>
    </tr>
    <tr>
      <th>K</th>
      <td>-0.289833</td>
      <td>-0.266087</td>
      <td>0.005396</td>
      <td>0.325958</td>
      <td>-0.193331</td>
      <td>1.000000</td>
      <td>-0.317836</td>
      <td>-0.042618</td>
      <td>-0.007719</td>
      <td>-0.010054</td>
    </tr>
    <tr>
      <th>Ca</th>
      <td>0.810403</td>
      <td>-0.275442</td>
      <td>-0.443750</td>
      <td>-0.259592</td>
      <td>-0.208732</td>
      <td>-0.317836</td>
      <td>1.000000</td>
      <td>-0.112841</td>
      <td>0.124968</td>
      <td>0.000952</td>
    </tr>
    <tr>
      <th>Ba</th>
      <td>-0.000386</td>
      <td>0.326603</td>
      <td>-0.492262</td>
      <td>0.479404</td>
      <td>-0.102151</td>
      <td>-0.042618</td>
      <td>-0.112841</td>
      <td>1.000000</td>
      <td>-0.058692</td>
      <td>0.575161</td>
    </tr>
    <tr>
      <th>Fe</th>
      <td>0.143010</td>
      <td>-0.241346</td>
      <td>0.083060</td>
      <td>-0.074402</td>
      <td>-0.094201</td>
      <td>-0.007719</td>
      <td>0.124968</td>
      <td>-0.058692</td>
      <td>1.000000</td>
      <td>-0.188278</td>
    </tr>
    <tr>
      <th>Type</th>
      <td>-0.164237</td>
      <td>0.502898</td>
      <td>-0.744993</td>
      <td>0.598829</td>
      <td>0.151565</td>
      <td>-0.010054</td>
      <td>0.000952</td>
      <td>0.575161</td>
      <td>-0.188278</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(20,10))
sns.heatmap(df.corr(numeric_only=True), annot=True);
```


    
![png](output_18_0.png)
    



```python
import matplotlib.pyplot as plt
import numpy as np


features = df.drop("Type", axis=1)

# Renk listesi 
colors = [
    "tab:blue", "tab:orange", "tab:green",
    "tab:red", "tab:purple", "tab:brown",
    "tab:pink", "tab:gray", "tab:olive"
]


fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 10))
axes = axes.flatten()


for i, column in enumerate(features.columns):
    axes[i].hist(
        features[column],
        bins=20,
        color=colors[i],
        edgecolor="black"
    )
    axes[i].set_title(column)


plt.suptitle("Feature Distributions — Özellik Dağılımları", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

```


    
![png](output_19_0.png)
    


### Train-Test Split---Train-Test Ayrımı


```python
x = df.drop("Type", axis=1)
y = df["Type"]
```


```python
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
```

### Scaling + Power Transform---Ölçeklendirme + Güç Dönüşümü


```python
scaler = StandardScaler()
pt = PowerTransformer(method="yeo-johnson")

x_train_scaled = scaler.fit_transform(x_train)
x_train_pt = pt.fit_transform(x_train_scaled)

x_test_scaled = scaler.transform(x_test)
x_test_pt = pt.transform(x_test_scaled)



#PowerTransformer---Corrects distribution
#StandardScaler---Equalizes scales

#PowerTransformer---Dağılımı düzeltir
#StandardScaler---Ölçekleri eşitler
```

### Modelling---Modelleme


```python
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(x_train_pt, y_train)
```




<style>#sk-container-id-1 {
  /* Definition of color scheme common for light and dark mode */
  --sklearn-color-text: #000;
  --sklearn-color-text-muted: #666;
  --sklearn-color-line: gray;
  /* Definition of color scheme for unfitted estimators */
  --sklearn-color-unfitted-level-0: #fff5e6;
  --sklearn-color-unfitted-level-1: #f6e4d2;
  --sklearn-color-unfitted-level-2: #ffe0b3;
  --sklearn-color-unfitted-level-3: chocolate;
  /* Definition of color scheme for fitted estimators */
  --sklearn-color-fitted-level-0: #f0f8ff;
  --sklearn-color-fitted-level-1: #d4ebff;
  --sklearn-color-fitted-level-2: #b3dbfd;
  --sklearn-color-fitted-level-3: cornflowerblue;

  /* Specific color for light theme */
  --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));
  --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, white)));
  --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));
  --sklearn-color-icon: #696969;

  @media (prefers-color-scheme: dark) {
    /* Redefinition of color scheme for dark theme */
    --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));
    --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, #111)));
    --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));
    --sklearn-color-icon: #878787;
  }
}

#sk-container-id-1 {
  color: var(--sklearn-color-text);
}

#sk-container-id-1 pre {
  padding: 0;
}

#sk-container-id-1 input.sk-hidden--visually {
  border: 0;
  clip: rect(1px 1px 1px 1px);
  clip: rect(1px, 1px, 1px, 1px);
  height: 1px;
  margin: -1px;
  overflow: hidden;
  padding: 0;
  position: absolute;
  width: 1px;
}

#sk-container-id-1 div.sk-dashed-wrapped {
  border: 1px dashed var(--sklearn-color-line);
  margin: 0 0.4em 0.5em 0.4em;
  box-sizing: border-box;
  padding-bottom: 0.4em;
  background-color: var(--sklearn-color-background);
}

#sk-container-id-1 div.sk-container {
  /* jupyter's `normalize.less` sets `[hidden] { display: none; }`
     but bootstrap.min.css set `[hidden] { display: none !important; }`
     so we also need the `!important` here to be able to override the
     default hidden behavior on the sphinx rendered scikit-learn.org.
     See: https://github.com/scikit-learn/scikit-learn/issues/21755 */
  display: inline-block !important;
  position: relative;
}

#sk-container-id-1 div.sk-text-repr-fallback {
  display: none;
}

div.sk-parallel-item,
div.sk-serial,
div.sk-item {
  /* draw centered vertical line to link estimators */
  background-image: linear-gradient(var(--sklearn-color-text-on-default-background), var(--sklearn-color-text-on-default-background));
  background-size: 2px 100%;
  background-repeat: no-repeat;
  background-position: center center;
}

/* Parallel-specific style estimator block */

#sk-container-id-1 div.sk-parallel-item::after {
  content: "";
  width: 100%;
  border-bottom: 2px solid var(--sklearn-color-text-on-default-background);
  flex-grow: 1;
}

#sk-container-id-1 div.sk-parallel {
  display: flex;
  align-items: stretch;
  justify-content: center;
  background-color: var(--sklearn-color-background);
  position: relative;
}

#sk-container-id-1 div.sk-parallel-item {
  display: flex;
  flex-direction: column;
}

#sk-container-id-1 div.sk-parallel-item:first-child::after {
  align-self: flex-end;
  width: 50%;
}

#sk-container-id-1 div.sk-parallel-item:last-child::after {
  align-self: flex-start;
  width: 50%;
}

#sk-container-id-1 div.sk-parallel-item:only-child::after {
  width: 0;
}

/* Serial-specific style estimator block */

#sk-container-id-1 div.sk-serial {
  display: flex;
  flex-direction: column;
  align-items: center;
  background-color: var(--sklearn-color-background);
  padding-right: 1em;
  padding-left: 1em;
}


/* Toggleable style: style used for estimator/Pipeline/ColumnTransformer box that is
clickable and can be expanded/collapsed.
- Pipeline and ColumnTransformer use this feature and define the default style
- Estimators will overwrite some part of the style using the `sk-estimator` class
*/

/* Pipeline and ColumnTransformer style (default) */

#sk-container-id-1 div.sk-toggleable {
  /* Default theme specific background. It is overwritten whether we have a
  specific estimator or a Pipeline/ColumnTransformer */
  background-color: var(--sklearn-color-background);
}

/* Toggleable label */
#sk-container-id-1 label.sk-toggleable__label {
  cursor: pointer;
  display: flex;
  width: 100%;
  margin-bottom: 0;
  padding: 0.5em;
  box-sizing: border-box;
  text-align: center;
  align-items: start;
  justify-content: space-between;
  gap: 0.5em;
}

#sk-container-id-1 label.sk-toggleable__label .caption {
  font-size: 0.6rem;
  font-weight: lighter;
  color: var(--sklearn-color-text-muted);
}

#sk-container-id-1 label.sk-toggleable__label-arrow:before {
  /* Arrow on the left of the label */
  content: "▸";
  float: left;
  margin-right: 0.25em;
  color: var(--sklearn-color-icon);
}

#sk-container-id-1 label.sk-toggleable__label-arrow:hover:before {
  color: var(--sklearn-color-text);
}

/* Toggleable content - dropdown */

#sk-container-id-1 div.sk-toggleable__content {
  max-height: 0;
  max-width: 0;
  overflow: hidden;
  text-align: left;
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content.fitted {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content pre {
  margin: 0.2em;
  border-radius: 0.25em;
  color: var(--sklearn-color-text);
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content.fitted pre {
  /* unfitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

#sk-container-id-1 input.sk-toggleable__control:checked~div.sk-toggleable__content {
  /* Expand drop-down */
  max-height: 200px;
  max-width: 100%;
  overflow: auto;
}

#sk-container-id-1 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {
  content: "▾";
}

/* Pipeline/ColumnTransformer-specific style */

#sk-container-id-1 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-label.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Estimator-specific style */

/* Colorize estimator box */
#sk-container-id-1 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-estimator.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-2);
}

#sk-container-id-1 div.sk-label label.sk-toggleable__label,
#sk-container-id-1 div.sk-label label {
  /* The background is the default theme color */
  color: var(--sklearn-color-text-on-default-background);
}

/* On hover, darken the color of the background */
#sk-container-id-1 div.sk-label:hover label.sk-toggleable__label {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-unfitted-level-2);
}

/* Label box, darken color on hover, fitted */
#sk-container-id-1 div.sk-label.fitted:hover label.sk-toggleable__label.fitted {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Estimator label */

#sk-container-id-1 div.sk-label label {
  font-family: monospace;
  font-weight: bold;
  display: inline-block;
  line-height: 1.2em;
}

#sk-container-id-1 div.sk-label-container {
  text-align: center;
}

/* Estimator-specific */
#sk-container-id-1 div.sk-estimator {
  font-family: monospace;
  border: 1px dotted var(--sklearn-color-border-box);
  border-radius: 0.25em;
  box-sizing: border-box;
  margin-bottom: 0.5em;
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-estimator.fitted {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

/* on hover */
#sk-container-id-1 div.sk-estimator:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-estimator.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Specification for estimator info (e.g. "i" and "?") */

/* Common style for "i" and "?" */

.sk-estimator-doc-link,
a:link.sk-estimator-doc-link,
a:visited.sk-estimator-doc-link {
  float: right;
  font-size: smaller;
  line-height: 1em;
  font-family: monospace;
  background-color: var(--sklearn-color-background);
  border-radius: 1em;
  height: 1em;
  width: 1em;
  text-decoration: none !important;
  margin-left: 0.5em;
  text-align: center;
  /* unfitted */
  border: var(--sklearn-color-unfitted-level-1) 1pt solid;
  color: var(--sklearn-color-unfitted-level-1);
}

.sk-estimator-doc-link.fitted,
a:link.sk-estimator-doc-link.fitted,
a:visited.sk-estimator-doc-link.fitted {
  /* fitted */
  border: var(--sklearn-color-fitted-level-1) 1pt solid;
  color: var(--sklearn-color-fitted-level-1);
}

/* On hover */
div.sk-estimator:hover .sk-estimator-doc-link:hover,
.sk-estimator-doc-link:hover,
div.sk-label-container:hover .sk-estimator-doc-link:hover,
.sk-estimator-doc-link:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

div.sk-estimator.fitted:hover .sk-estimator-doc-link.fitted:hover,
.sk-estimator-doc-link.fitted:hover,
div.sk-label-container:hover .sk-estimator-doc-link.fitted:hover,
.sk-estimator-doc-link.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

/* Span, style for the box shown on hovering the info icon */
.sk-estimator-doc-link span {
  display: none;
  z-index: 9999;
  position: relative;
  font-weight: normal;
  right: .2ex;
  padding: .5ex;
  margin: .5ex;
  width: min-content;
  min-width: 20ex;
  max-width: 50ex;
  color: var(--sklearn-color-text);
  box-shadow: 2pt 2pt 4pt #999;
  /* unfitted */
  background: var(--sklearn-color-unfitted-level-0);
  border: .5pt solid var(--sklearn-color-unfitted-level-3);
}

.sk-estimator-doc-link.fitted span {
  /* fitted */
  background: var(--sklearn-color-fitted-level-0);
  border: var(--sklearn-color-fitted-level-3);
}

.sk-estimator-doc-link:hover span {
  display: block;
}

/* "?"-specific style due to the `<a>` HTML tag */

#sk-container-id-1 a.estimator_doc_link {
  float: right;
  font-size: 1rem;
  line-height: 1em;
  font-family: monospace;
  background-color: var(--sklearn-color-background);
  border-radius: 1rem;
  height: 1rem;
  width: 1rem;
  text-decoration: none;
  /* unfitted */
  color: var(--sklearn-color-unfitted-level-1);
  border: var(--sklearn-color-unfitted-level-1) 1pt solid;
}

#sk-container-id-1 a.estimator_doc_link.fitted {
  /* fitted */
  border: var(--sklearn-color-fitted-level-1) 1pt solid;
  color: var(--sklearn-color-fitted-level-1);
}

/* On hover */
#sk-container-id-1 a.estimator_doc_link:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

#sk-container-id-1 a.estimator_doc_link.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-3);
}
</style><div id="sk-container-id-1" class="sk-top-container"><div class="sk-text-repr-fallback"><pre>RandomForestClassifier(n_estimators=200, random_state=42)</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-1" type="checkbox" checked><label for="sk-estimator-id-1" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>RandomForestClassifier</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.RandomForestClassifier.html">?<span>Documentation for RandomForestClassifier</span></a><span class="sk-estimator-doc-link fitted">i<span>Fitted</span></span></div></label><div class="sk-toggleable__content fitted"><pre>RandomForestClassifier(n_estimators=200, random_state=42)</pre></div> </div></div></div></div>




```python
y_pred = model.predict(x_test_pt)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

    Accuracy: 0.813953488372093
                  precision    recall  f1-score   support
    
               1       0.76      0.93      0.84        14
               2       0.83      0.67      0.74        15
               3       1.00      0.67      0.80         3
               5       0.67      0.67      0.67         3
               6       0.67      1.00      0.80         2
               7       1.00      1.00      1.00         6
    
        accuracy                           0.81        43
       macro avg       0.82      0.82      0.81        43
    weighted avg       0.83      0.81      0.81        43
    
    


```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_norm,
    display_labels=model.classes_
)

disp.plot(
    cmap="tab20b",
    xticks_rotation=45,
    values_format=".2f"
)

plt.title("Normalized Confusion Matrix - Glass Classification")
plt.show()

```


    
![png](output_28_0.png)
    



```python
import matplotlib.pyplot as plt
import numpy as np

importances = model.feature_importances_

feature_importance = pd.Series(
    importances,
    index=x.columns   
).sort_values(ascending=False)


colors =plt.cm.YlGnBu(
    np.linspace(0.9, 0.3, len(feature_importance))
)

plt.figure(figsize=(8, 5))
feature_importance.plot(
    kind="bar",
    color=colors,
    edgecolor="black"
)

plt.title("Feature Importance (Random Forest)===Model Tahminini Etkileyen Kimyasal Özelliklerin Ağırlığı")
plt.ylabel("Importance Score")
plt.xlabel("Features")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

```


    
![png](output_29_0.png)
    



```python

```
