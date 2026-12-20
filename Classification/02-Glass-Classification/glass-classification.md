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
/kaggle/input/glass/glass.csv
```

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

| | RI | Na | Mg | Al | Si | K | Ca | Ba | Fe | Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 1.52101 | 13.64 | 4.49 | 1.10 | 71.78 | 0.06 | 8.75 | 0.0 | 0.0 | 1 |
| **1** | 1.51761 | 13.89 | 3.60 | 1.36 | 72.73 | 0.48 | 7.83 | 0.0 | 0.0 | 1 |
| **2** | 1.51618 | 13.53 | 3.55 | 1.54 | 72.99 | 0.39 | 7.78 | 0.0 | 0.0 | 1 |
| **3** | 1.51766 | 13.21 | 3.69 | 1.29 | 72.61 | 0.57 | 8.22 | 0.0 | 0.0 | 1 |
| **4** | 1.51742 | 13.27 | 3.62 | 1.24 | 73.08 | 0.55 | 8.07 | 0.0 | 0.0 | 1 |

```python
df.tail()
```

| | RI | Na | Mg | Al | Si | K | Ca | Ba | Fe | Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **209** | 1.51623 | 14.14 | 0.0 | 2.88 | 72.61 | 0.08 | 9.18 | 1.06 | 0.0 | 7 |
| **210** | 1.51685 | 14.92 | 0.0 | 1.99 | 73.06 | 0.00 | 8.40 | 1.59 | 0.0 | 7 |
| **211** | 1.52065 | 14.36 | 0.0 | 2.02 | 73.42 | 0.00 | 8.44 | 1.64 | 0.0 | 7 |
| **212** | 1.51651 | 14.38 | 0.0 | 1.94 | 73.61 | 0.00 | 8.48 | 1.57 | 0.0 | 7 |
| **213** | 1.51711 | 14.23 | 0.0 | 2.08 | 73.36 | 0.00 | 8.62 | 1.67 | 0.0 | 7 |

```python
df.describe()
```

| | RI | Na | Mg | Al | Si | K | Ca | Ba | Fe | Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **count** | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 | 214.000000 |
| **mean** | 1.518365 | 13.407850 | 2.684533 | 1.444907 | 72.650935 | 0.497056 | 8.956963 | 0.175047 | 0.057009 | 2.780374 |
| **std** | 0.003037 | 0.816604 | 1.442408 | 0.499270 | 0.774546 | 0.652192 | 1.423153 | 0.497219 | 0.097439 | 2.103739 |
| **min** | 1.511150 | 10.730000 | 0.000000 | 0.290000 | 69.810000 | 0.000000 | 5.430000 | 0.000000 | 0.000000 | 1.000000 |
| **25%** | 1.516522 | 12.907500 | 2.115000 | 1.190000 | 72.280000 | 0.122500 | 8.240000 | 0.000000 | 0.000000 | 1.000000 |
| **50%** | 1.517680 | 13.300000 | 3.480000 | 1.360000 | 72.790000 | 0.555000 | 8.600000 | 0.000000 | 0.000000 | 2.000000 |
| **75%** | 1.519157 | 13.825000 | 3.600000 | 1.630000 | 73.087500 | 0.610000 | 9.172500 | 0.000000 | 0.100000 | 3.000000 |
| **max** | 1.533930 | 17.380000 | 4.490000 | 3.500000 | 75.410000 | 6.210000 | 16.190000 | 3.150000 | 0.510000 | 7.000000 |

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
```

```python
df.isnull().sum()
```

```text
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
```

```python
df.shape
```

```text
(214, 10)
```

```python
df.columns
```

```text
Index(['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type'], dtype='object')
```

```python
df.corr(numeric_only=True)
```

| | RI | Na | Mg | Al | Si | K | Ca | Ba | Fe | Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RI** | 1.000000 | -0.191885 | -0.122274 | -0.407326 | -0.542052 | -0.289833 | 0.810403 | -0.000386 | 0.143010 | -0.164237 |
| **Na** | -0.191885 | 1.000000 | -0.273732 | 0.156794 | -0.069809 | -0.266087 | -0.275442 | 0.326603 | -0.241346 | 0.502898 |
| **Mg** | -0.122274 | -0.273732 | 1.000000 | -0.481799 | -0.165927 | 0.005396 | -0.443750 | -0.492262 | 0.083060 | -0.744993 |
| **Al** | -0.407326 | 0.156794 | -0.481799 | 1.000000 | -0.005524 | 0.325958 | -0.259592 | 0.479404 | -0.074402 | 0.598829 |
| **Si** | -0.542052 | -0.069809 | -0.165927 | -0.005524 | 1.000000 | -0.193331 | -0.208732 | -0.102151 | -0.094201 | 0.151565 |
| **K** | -0.289833 | -0.266087 | 0.005396 | 0.325958 | -0.193331 | 1.000000 | -0.317836 | -0.042618 | -0.007719 | -0.010054 |
| **Ca** | 0.810403 | -0.275442 | -0.443750 | -0.259592 | -0.208732 | -0.317836 | 1.000000 | -0.112841 | 0.124968 | 0.000952 |
| **Ba** | -0.000386 | 0.326603 | -0.492262 | 0.479404 | -0.102151 | -0.042618 | -0.112841 | 1.000000 | -0.058692 | 0.575161 |
| **Fe** | 0.143010 | -0.241346 | 0.083060 | -0.074402 | -0.094201 | -0.007719 | 0.124968 | -0.058692 | 1.000000 | -0.188278 |
| **Type** | -0.164237 | 0.502898 | -0.744993 | 0.598829 | 0.151565 | -0.010054 | 0.000952 | 0.575161 | -0.188278 | 1.000000 |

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

```text
RandomForestClassifier(n_estimators=200, random_state=42)
```

```python
y_pred = model.predict(x_test_pt)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

```text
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
```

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
