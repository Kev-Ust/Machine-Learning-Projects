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
/kaggle/input/gender-classification/Transformed Data Set - Sheet1.csv
```

## Gender Classification---Cinsiyet Sınıflandırması

### The Aim Of The Project

#### *This project is a Machine Learning classification project that aims to predict gender (Male/Female) using people's preferences (color, beverage, hobbies, etc.).*

```python
#Bu proje, kişilerin tercihleri (renk, içecek, hobi vb.) kullanılarak 
#cinsiyet (Erkek/Kadın) tahmin etmeyi amaçlayan bir 
#Makine Öğrenmesi sınıflandırma projesidir.
```

<img src='https://img.freepik.com/premium-vector/free-vector-flat-design-male-female-symbols_634294-1930.jpg' width=460>

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score

from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB
```

```python
df = pd.read_csv('/kaggle/input/gender-classification/Transformed Data Set - Sheet1.csv')
```

```python
df.head()
```

| | Favorite Color | Favorite Music Genre | Favorite Beverage | Favorite Soft Drink | Gender |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | Cool | Rock | Vodka | 7UP/Sprite | F |
| **1** | Neutral | Hip hop | Vodka | Coca Cola/Pepsi | F |
| **2** | Warm | Rock | Wine | Coca Cola/Pepsi | F |
| **3** | Warm | Folk/Traditional | Whiskey | Fanta | F |
| **4** | Cool | Rock | Vodka | Coca Cola/Pepsi | F |

```python
df.tail()
```

| | Favorite Color | Favorite Music Genre | Favorite Beverage | Favorite Soft Drink | Gender |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **61** | Cool | Rock | Vodka | Coca Cola/Pepsi | M |
| **62** | Cool | Hip hop | Beer | Coca Cola/Pepsi | M |
| **63** | Neutral | Hip hop | Doesn't drink | Fanta | M |
| **64** | Cool | Rock | Wine | Coca Cola/Pepsi | M |
| **65** | Cool | Electronic | Beer | Coca Cola/Pepsi | M |

```python
df.describe()
```

| | Favorite Color | Favorite Music Genre | Favorite Beverage | Favorite Soft Drink | Gender |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **count** | 66 | 66 | 66 | 66 | 66 |
| **unique** | 3 | 7 | 6 | 4 | 2 |
| **top** | Cool | Rock | Doesn't drink | Coca Cola/Pepsi | F |
| **freq** | 37 | 19 | 14 | 32 | 33 |

```python
df.info()
```

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 66 entries, 0 to 65
Data columns (total 5 columns):
 #   Column                Non-Null Count  Dtype 
---  ------                --------------  ----- 
 0   Favorite Color        66 non-null     object
 1   Favorite Music Genre  66 non-null     object
 2   Favorite Beverage     66 non-null     object
 3   Favorite Soft Drink   66 non-null     object
 4   Gender                66 non-null     object
dtypes: object(5)
memory usage: 2.7+ KB
```

```python
df.isnull().sum()
```

```text
Favorite Color          0
Favorite Music Genre    0
Favorite Beverage       0
Favorite Soft Drink     0
Gender                  0
dtype: int64
```

```python
df.shape
```

```text
(66, 5)
```

```python
df['Gender'].value_counts()
```

```text
Gender
F    33
M    33
Name: count, dtype: int64
```

```python
df.corr(numeric_only=True)
```

```text
Empty DataFrame
Columns: []
Index: []
```

```python
df.columns
```

```text
Index(['Favorite Color', 'Favorite Music Genre', 'Favorite Beverage',
       'Favorite Soft Drink', 'Gender'],
      dtype='object')
```

```python
df['Gender'].value_counts()
```

```text
Gender
F    33
M    33
Name: count, dtype: int64
```

```python
plt.figure(figsize=(9,6))
sns.countplot(data=df, x="Favorite Music Genre", hue="Gender")
plt.title("Favorite Music Genre by Gender=Cinsiyete Göre Müzik Türü Dağılımı")
plt.xticks(rotation=45)
plt.show()
```

![png](output_17_0.png)

```python
import matplotlib.pyplot as plt

favorite_beverages = df["Favorite Beverage"].value_counts()

plt.figure(figsize=(7, 5))
favorite_beverages.plot.pie(
    autopct='%1.1f%%',
    startangle=90,
    title="Favorite Beverage Distribution=En Sevilen İçecek Dağılımı"
)
plt.ylabel('')  
plt.show()
```

![png](output_18_0.png)

```python
plt.figure(figsize=(7,5))
sns.countplot(data=df, x="Favorite Color", hue="Gender")
plt.title("Favorite Color by Gender=Cinsiyete Göre Favori Renk")
plt.show()
```

![png](output_19_0.png)

```python
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

# Kategorik kolonlar
cat_columns = [
    'Favorite Color',
    'Favorite Music Genre',
    'Favorite Beverage',
    'Favorite Soft Drink'
]

ohe = OneHotEncoder(sparse_output=False)
encoded_array = ohe.fit_transform(df[cat_columns])

encoded_cols = ohe.get_feature_names_out(cat_columns)

df_encoded = pd.DataFrame(encoded_array, columns=encoded_cols)

df_gender = df[['Gender']].copy()
df_gender['Gender'] = df_gender['Gender'].map({'F': 1, 'M': 0})

df_final = pd.concat([df_gender, df_encoded], axis=1)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1200)

df_final.head()
```

| | Gender | Favorite Color_Cool | Favorite Color_Neutral | Favorite Color_Warm | Favorite Music Genre_Electronic | Favorite Music Genre_Folk/Traditional | Favorite Music Genre_Hip hop | Favorite Music Genre_Jazz/Blues | Favorite Music Genre_Pop | Favorite Music Genre_R&B and soul | Favorite Music Genre_Rock | Favorite Beverage_Beer | Favorite Beverage_Doesn't drink | Favorite Beverage_Other | Favorite Beverage_Vodka | Favorite Beverage_Whiskey | Favorite Beverage_Wine | Favorite Soft Drink_7UP/Sprite | Favorite Soft Drink_Coca Cola/Pepsi | Favorite Soft Drink_Fanta | Favorite Soft Drink_Other |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 |
| **1** | 1 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| **2** | 1 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| **3** | 1 | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| **4** | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |

### Modelling

```python
# Modelleme
```

```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score

from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB
```

```python
x = df_final.drop('Gender', axis=1)
y = df_final['Gender']
```

```python
from sklearn.model_selection import train_test_split
```

```python
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.20, random_state=42)
```

```python
L = LogisticRegression()
```

```python
L.fit(x_train,y_train)
```

```text
LogisticRegression()
```

```python
Ltahmin = L.predict(x_test)
```

```python
accuracy_score(y_test,Ltahmin)
```

```text
0.7142857142857143
```

```python
sns.heatmap(confusion_matrix(y_test,Ltahmin),annot=True)
```

![png](output_31_1.png)

```python
d = DecisionTreeClassifier()
```

```python
d.fit(x_train,y_train)
```

```text
DecisionTreeClassifier()
```

```python
dtahmin = d.predict(x_test)
```

```python
accuracy_score(y_test,dtahmin)
```

```text
0.6428571428571429
```

```python
h = GradientBoostingClassifier()
```

```python
h.fit(x_train,y_train)
```

```text
GradientBoostingClassifier()
```

```python
htahmin = h.predict(x_test)
```

```python
accuracy_score(y_test,htahmin)
```

```text
0.7142857142857143
```

```python
htahmin = h.predict(x_test)
```

```python
accuracy_score(y_test,htahmin)
```

```text
0.7142857142857143
```

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB

from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

b = BernoulliNB()
l = LogisticRegression()
d = DecisionTreeClassifier()
r = RandomForestClassifier()
gb = GradientBoostingClassifier()
kn = KNeighborsClassifier()
ab = AdaBoostClassifier()
mn = MultinomialNB()

def algo_test(x, y):
    modeller=[ b, l, d, r, gb, kn, ab, mn]
    isimler=["BernoulliNB", "LogisticRegression", "DecisionTreeClassifier", 
             "RandomForestClassifier", "GradientBoostingClassifier", "KNeighborsClassifier",
             "AdaBoostClassifier", "MultinomialNB"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.3, random_state = 42)
    
    accuracy = []
    precision = []
    recall = []
    f1 = []
    mdl=[]

    print("Veriler hazır modeller deneniyor")
    for model in modeller:
        print(model, " modeli eğitiliyor!..")
        model=model.fit(x_train,y_train)
        tahmin=model.predict(x_test)
        mdl.append(model)
        accuracy.append(accuracy_score(y_test, tahmin))
        precision.append(precision_score(y_test, tahmin, average="micro"))
        recall.append(recall_score(y_test, tahmin, average="micro"))
        f1.append(f1_score(y_test, tahmin, average="micro"))
        print(confusion_matrix(y_test, tahmin))

    print("Eğitim tamamlandı.")
    
    metrics=pd.DataFrame(columns=["Accuracy", "Precision", "Recall", "F1", "Model"], index=isimler)
    metrics["Accuracy"] = accuracy
    metrics["Precision"] = precision  
    metrics["Recall"] = recall
    metrics["F1"] = f1
    metrics["Model"]=mdl

    metrics.sort_values("F1", ascending=False, inplace=True)

    print("En başarılı model: ", metrics.iloc[0].name)
    model=metrics.iloc[0,-1]
    tahmin=model.predict(np.array(x_test) if model==kn else x_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, tahmin))
    print("classification Report:")
    print(classification_report(y_test, tahmin))
    print("Diğer Modeller:")
    
    return metrics.drop("Model", axis=1)
```

```python
algo_test(x,y)
```

```text
Veriler hazır modeller deneniyor
BernoulliNB()  modeli eğitiliyor!..
[[5 4]
 [8 3]]
LogisticRegression()  modeli eğitiliyor!..
[[4 5]
 [8 3]]
DecisionTreeClassifier()  modeli eğitiliyor!..
[[1 8]
 [3 8]]
RandomForestClassifier()  modeli eğitiliyor!..
[[2 7]
 [4 7]]
GradientBoostingClassifier()  modeli eğitiliyor!..
[[3 6]
 [4 7]]
KNeighborsClassifier()  modeli eğitiliyor!..
[[2 7]
 [4 7]]
AdaBoostClassifier()  modeli eğitiliyor!..
[[4 5]
 [8 3]]
MultinomialNB()  modeli eğitiliyor!..
[[5 4]
 [8 3]]
Eğitim tamamlandı.
En başarılı model:  GradientBoostingClassifier
Confusion Matrix:
[[3 6]
 [4 7]]
classification Report:
              precision    recall  f1-score   support

           0       0.43      0.33      0.38         9
           1       0.54      0.64      0.58        11

    accuracy                           0.50        20
   macro avg       0.48      0.48      0.48        20
weighted avg       0.49      0.50      0.49        20

Diğer Modeller:
```

| | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- | :--- |
| **GradientBoostingClassifier** | 0.50 | 0.50 | 0.50 | 0.50 |
| **DecisionTreeClassifier** | 0.45 | 0.45 | 0.45 | 0.45 |
| **RandomForestClassifier** | 0.45 | 0.45 | 0.45 | 0.45 |
| **KNeighborsClassifier** | 0.45 | 0.45 | 0.45 | 0.45 |
| **BernoulliNB** | 0.40 | 0.40 | 0.40 | 0.40 |
| **MultinomialNB** | 0.40 | 0.40 | 0.40 | 0.40 |
| **LogisticRegression** | 0.35 | 0.35 | 0.35 | 0.35 |
| **AdaBoostClassifier** | 0.35 | 0.35 | 0.35 | 0.35 |

```python
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

data = {
    'Accuracy':  [0.50, 0.45, 0.45, 0.45, 0.40, 0.40, 0.35, 0.35],
    'Precision': [0.50, 0.45, 0.45, 0.45, 0.40, 0.40, 0.35, 0.35],
    'Recall':    [0.50, 0.45, 0.45, 0.45, 0.40, 0.40, 0.35, 0.35],
    'F1':        [0.50, 0.45, 0.45, 0.45, 0.40, 0.40, 0.35, 0.35]
}

models = [
    'GradientBoosting',
    'DecisionTree',
    'RandomForest',
    'KNN',
    'BernoulliNB',
    'MultinomialNB',
    'LogisticRegression',
    'AdaBoost'
]

df_heat = pd.DataFrame(data, index=models)

plt.figure()
plt.imshow(df_heat.values)
plt.colorbar(label='Score')

plt.xticks(range(len(df_heat.columns)), df_heat.columns)
plt.yticks(range(len(df_heat.index)), df_heat.index)

plt.title('Model Performance Heatmap')
plt.xlabel('Metrics')
plt.ylabel('Models')

for i in range(len(df_heat.index)):
    for j in range(len(df_heat.columns)):
        plt.text(j, i, f"{df_heat.values[i, j]:.2f}",
                 ha='center', va='center')

plt.tight_layout()
plt.show()
```

![png](output_42_0.png)
