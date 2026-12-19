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

    /kaggle/input/gender-classification/Transformed Data Set - Sheet1.csv
    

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
      <th>Favorite Color</th>
      <th>Favorite Music Genre</th>
      <th>Favorite Beverage</th>
      <th>Favorite Soft Drink</th>
      <th>Gender</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Cool</td>
      <td>Rock</td>
      <td>Vodka</td>
      <td>7UP/Sprite</td>
      <td>F</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Neutral</td>
      <td>Hip hop</td>
      <td>Vodka</td>
      <td>Coca Cola/Pepsi</td>
      <td>F</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Warm</td>
      <td>Rock</td>
      <td>Wine</td>
      <td>Coca Cola/Pepsi</td>
      <td>F</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Warm</td>
      <td>Folk/Traditional</td>
      <td>Whiskey</td>
      <td>Fanta</td>
      <td>F</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Cool</td>
      <td>Rock</td>
      <td>Vodka</td>
      <td>Coca Cola/Pepsi</td>
      <td>F</td>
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
      <th>Favorite Color</th>
      <th>Favorite Music Genre</th>
      <th>Favorite Beverage</th>
      <th>Favorite Soft Drink</th>
      <th>Gender</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>61</th>
      <td>Cool</td>
      <td>Rock</td>
      <td>Vodka</td>
      <td>Coca Cola/Pepsi</td>
      <td>M</td>
    </tr>
    <tr>
      <th>62</th>
      <td>Cool</td>
      <td>Hip hop</td>
      <td>Beer</td>
      <td>Coca Cola/Pepsi</td>
      <td>M</td>
    </tr>
    <tr>
      <th>63</th>
      <td>Neutral</td>
      <td>Hip hop</td>
      <td>Doesn't drink</td>
      <td>Fanta</td>
      <td>M</td>
    </tr>
    <tr>
      <th>64</th>
      <td>Cool</td>
      <td>Rock</td>
      <td>Wine</td>
      <td>Coca Cola/Pepsi</td>
      <td>M</td>
    </tr>
    <tr>
      <th>65</th>
      <td>Cool</td>
      <td>Electronic</td>
      <td>Beer</td>
      <td>Coca Cola/Pepsi</td>
      <td>M</td>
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
      <th>Favorite Color</th>
      <th>Favorite Music Genre</th>
      <th>Favorite Beverage</th>
      <th>Favorite Soft Drink</th>
      <th>Gender</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>66</td>
      <td>66</td>
      <td>66</td>
      <td>66</td>
      <td>66</td>
    </tr>
    <tr>
      <th>unique</th>
      <td>3</td>
      <td>7</td>
      <td>6</td>
      <td>4</td>
      <td>2</td>
    </tr>
    <tr>
      <th>top</th>
      <td>Cool</td>
      <td>Rock</td>
      <td>Doesn't drink</td>
      <td>Coca Cola/Pepsi</td>
      <td>F</td>
    </tr>
    <tr>
      <th>freq</th>
      <td>37</td>
      <td>19</td>
      <td>14</td>
      <td>32</td>
      <td>33</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.info()
```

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
    


```python
df.isnull().sum()
```




    Favorite Color          0
    Favorite Music Genre    0
    Favorite Beverage       0
    Favorite Soft Drink     0
    Gender                  0
    dtype: int64




```python
df.shape
```




    (66, 5)




```python
df['Gender'].value_counts()
```




    Gender
    F    33
    M    33
    Name: count, dtype: int64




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
    </tr>
  </thead>
  <tbody>
  </tbody>
</table>
</div>




```python
df.columns
```




    Index(['Favorite Color', 'Favorite Music Genre', 'Favorite Beverage',
           'Favorite Soft Drink', 'Gender'],
          dtype='object')




```python
df['Gender'].value_counts()
```




    Gender
    F    33
    M    33
    Name: count, dtype: int64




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
      <th>Gender</th>
      <th>Favorite Color_Cool</th>
      <th>Favorite Color_Neutral</th>
      <th>Favorite Color_Warm</th>
      <th>Favorite Music Genre_Electronic</th>
      <th>Favorite Music Genre_Folk/Traditional</th>
      <th>Favorite Music Genre_Hip hop</th>
      <th>Favorite Music Genre_Jazz/Blues</th>
      <th>Favorite Music Genre_Pop</th>
      <th>Favorite Music Genre_R&amp;B and soul</th>
      <th>Favorite Music Genre_Rock</th>
      <th>Favorite Beverage_Beer</th>
      <th>Favorite Beverage_Doesn't drink</th>
      <th>Favorite Beverage_Other</th>
      <th>Favorite Beverage_Vodka</th>
      <th>Favorite Beverage_Whiskey</th>
      <th>Favorite Beverage_Wine</th>
      <th>Favorite Soft Drink_7UP/Sprite</th>
      <th>Favorite Soft Drink_Coca Cola/Pepsi</th>
      <th>Favorite Soft Drink_Fanta</th>
      <th>Favorite Soft Drink_Other</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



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
L= LogisticRegression()
```


```python
L.fit(x_train,y_train)
```




<style>#sk-container-id-1 {color: black;background-color: white;}#sk-container-id-1 pre{padding: 0;}#sk-container-id-1 div.sk-toggleable {background-color: white;}#sk-container-id-1 label.sk-toggleable__label {cursor: pointer;display: block;width: 100%;margin-bottom: 0;padding: 0.3em;box-sizing: border-box;text-align: center;}#sk-container-id-1 label.sk-toggleable__label-arrow:before {content: "▸";float: left;margin-right: 0.25em;color: #696969;}#sk-container-id-1 label.sk-toggleable__label-arrow:hover:before {color: black;}#sk-container-id-1 div.sk-estimator:hover label.sk-toggleable__label-arrow:before {color: black;}#sk-container-id-1 div.sk-toggleable__content {max-height: 0;max-width: 0;overflow: hidden;text-align: left;background-color: #f0f8ff;}#sk-container-id-1 div.sk-toggleable__content pre {margin: 0.2em;color: black;border-radius: 0.25em;background-color: #f0f8ff;}#sk-container-id-1 input.sk-toggleable__control:checked~div.sk-toggleable__content {max-height: 200px;max-width: 100%;overflow: auto;}#sk-container-id-1 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {content: "▾";}#sk-container-id-1 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-1 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-1 input.sk-hidden--visually {border: 0;clip: rect(1px 1px 1px 1px);clip: rect(1px, 1px, 1px, 1px);height: 1px;margin: -1px;overflow: hidden;padding: 0;position: absolute;width: 1px;}#sk-container-id-1 div.sk-estimator {font-family: monospace;background-color: #f0f8ff;border: 1px dotted black;border-radius: 0.25em;box-sizing: border-box;margin-bottom: 0.5em;}#sk-container-id-1 div.sk-estimator:hover {background-color: #d4ebff;}#sk-container-id-1 div.sk-parallel-item::after {content: "";width: 100%;border-bottom: 1px solid gray;flex-grow: 1;}#sk-container-id-1 div.sk-label:hover label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-1 div.sk-serial::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: 0;}#sk-container-id-1 div.sk-serial {display: flex;flex-direction: column;align-items: center;background-color: white;padding-right: 0.2em;padding-left: 0.2em;position: relative;}#sk-container-id-1 div.sk-item {position: relative;z-index: 1;}#sk-container-id-1 div.sk-parallel {display: flex;align-items: stretch;justify-content: center;background-color: white;position: relative;}#sk-container-id-1 div.sk-item::before, #sk-container-id-1 div.sk-parallel-item::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: -1;}#sk-container-id-1 div.sk-parallel-item {display: flex;flex-direction: column;z-index: 1;position: relative;background-color: white;}#sk-container-id-1 div.sk-parallel-item:first-child::after {align-self: flex-end;width: 50%;}#sk-container-id-1 div.sk-parallel-item:last-child::after {align-self: flex-start;width: 50%;}#sk-container-id-1 div.sk-parallel-item:only-child::after {width: 0;}#sk-container-id-1 div.sk-dashed-wrapped {border: 1px dashed gray;margin: 0 0.4em 0.5em 0.4em;box-sizing: border-box;padding-bottom: 0.4em;background-color: white;}#sk-container-id-1 div.sk-label label {font-family: monospace;font-weight: bold;display: inline-block;line-height: 1.2em;}#sk-container-id-1 div.sk-label-container {text-align: center;}#sk-container-id-1 div.sk-container {/* jupyter's `normalize.less` sets `[hidden] { display: none; }` but bootstrap.min.css set `[hidden] { display: none !important; }` so we also need the `!important` here to be able to override the default hidden behavior on the sphinx rendered scikit-learn.org. See: https://github.com/scikit-learn/scikit-learn/issues/21755 */display: inline-block !important;position: relative;}#sk-container-id-1 div.sk-text-repr-fallback {display: none;}</style><div id="sk-container-id-1" class="sk-top-container"><div class="sk-text-repr-fallback"><pre>LogisticRegression()</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item"><div class="sk-estimator sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-1" type="checkbox" checked><label for="sk-estimator-id-1" class="sk-toggleable__label sk-toggleable__label-arrow">LogisticRegression</label><div class="sk-toggleable__content"><pre>LogisticRegression()</pre></div></div></div></div></div>




```python
Ltahmin=L.predict(x_test)
```


```python
accuracy_score(y_test,Ltahmin)
```




    0.7142857142857143




```python
sns.heatmap(confusion_matrix(y_test,Ltahmin),annot=True)
```




    <Axes: >




    
![png](output_31_1.png)
    



```python
d=DecisionTreeClassifier()
```


```python
d.fit(x_train,y_train)
```




<style>#sk-container-id-2 {color: black;background-color: white;}#sk-container-id-2 pre{padding: 0;}#sk-container-id-2 div.sk-toggleable {background-color: white;}#sk-container-id-2 label.sk-toggleable__label {cursor: pointer;display: block;width: 100%;margin-bottom: 0;padding: 0.3em;box-sizing: border-box;text-align: center;}#sk-container-id-2 label.sk-toggleable__label-arrow:before {content: "▸";float: left;margin-right: 0.25em;color: #696969;}#sk-container-id-2 label.sk-toggleable__label-arrow:hover:before {color: black;}#sk-container-id-2 div.sk-estimator:hover label.sk-toggleable__label-arrow:before {color: black;}#sk-container-id-2 div.sk-toggleable__content {max-height: 0;max-width: 0;overflow: hidden;text-align: left;background-color: #f0f8ff;}#sk-container-id-2 div.sk-toggleable__content pre {margin: 0.2em;color: black;border-radius: 0.25em;background-color: #f0f8ff;}#sk-container-id-2 input.sk-toggleable__control:checked~div.sk-toggleable__content {max-height: 200px;max-width: 100%;overflow: auto;}#sk-container-id-2 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {content: "▾";}#sk-container-id-2 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-2 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-2 input.sk-hidden--visually {border: 0;clip: rect(1px 1px 1px 1px);clip: rect(1px, 1px, 1px, 1px);height: 1px;margin: -1px;overflow: hidden;padding: 0;position: absolute;width: 1px;}#sk-container-id-2 div.sk-estimator {font-family: monospace;background-color: #f0f8ff;border: 1px dotted black;border-radius: 0.25em;box-sizing: border-box;margin-bottom: 0.5em;}#sk-container-id-2 div.sk-estimator:hover {background-color: #d4ebff;}#sk-container-id-2 div.sk-parallel-item::after {content: "";width: 100%;border-bottom: 1px solid gray;flex-grow: 1;}#sk-container-id-2 div.sk-label:hover label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-2 div.sk-serial::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: 0;}#sk-container-id-2 div.sk-serial {display: flex;flex-direction: column;align-items: center;background-color: white;padding-right: 0.2em;padding-left: 0.2em;position: relative;}#sk-container-id-2 div.sk-item {position: relative;z-index: 1;}#sk-container-id-2 div.sk-parallel {display: flex;align-items: stretch;justify-content: center;background-color: white;position: relative;}#sk-container-id-2 div.sk-item::before, #sk-container-id-2 div.sk-parallel-item::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: -1;}#sk-container-id-2 div.sk-parallel-item {display: flex;flex-direction: column;z-index: 1;position: relative;background-color: white;}#sk-container-id-2 div.sk-parallel-item:first-child::after {align-self: flex-end;width: 50%;}#sk-container-id-2 div.sk-parallel-item:last-child::after {align-self: flex-start;width: 50%;}#sk-container-id-2 div.sk-parallel-item:only-child::after {width: 0;}#sk-container-id-2 div.sk-dashed-wrapped {border: 1px dashed gray;margin: 0 0.4em 0.5em 0.4em;box-sizing: border-box;padding-bottom: 0.4em;background-color: white;}#sk-container-id-2 div.sk-label label {font-family: monospace;font-weight: bold;display: inline-block;line-height: 1.2em;}#sk-container-id-2 div.sk-label-container {text-align: center;}#sk-container-id-2 div.sk-container {/* jupyter's `normalize.less` sets `[hidden] { display: none; }` but bootstrap.min.css set `[hidden] { display: none !important; }` so we also need the `!important` here to be able to override the default hidden behavior on the sphinx rendered scikit-learn.org. See: https://github.com/scikit-learn/scikit-learn/issues/21755 */display: inline-block !important;position: relative;}#sk-container-id-2 div.sk-text-repr-fallback {display: none;}</style><div id="sk-container-id-2" class="sk-top-container"><div class="sk-text-repr-fallback"><pre>DecisionTreeClassifier()</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item"><div class="sk-estimator sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-2" type="checkbox" checked><label for="sk-estimator-id-2" class="sk-toggleable__label sk-toggleable__label-arrow">DecisionTreeClassifier</label><div class="sk-toggleable__content"><pre>DecisionTreeClassifier()</pre></div></div></div></div></div>




```python
dtahmin=d.predict(x_test)
```


```python
accuracy_score(y_test,dtahmin)
```




    0.6428571428571429




```python
h=GradientBoostingClassifier()
```


```python
h.fit(x_train,y_train)
```




<style>#sk-container-id-3 {color: black;background-color: white;}#sk-container-id-3 pre{padding: 0;}#sk-container-id-3 div.sk-toggleable {background-color: white;}#sk-container-id-3 label.sk-toggleable__label {cursor: pointer;display: block;width: 100%;margin-bottom: 0;padding: 0.3em;box-sizing: border-box;text-align: center;}#sk-container-id-3 label.sk-toggleable__label-arrow:before {content: "▸";float: left;margin-right: 0.25em;color: #696969;}#sk-container-id-3 label.sk-toggleable__label-arrow:hover:before {color: black;}#sk-container-id-3 div.sk-estimator:hover label.sk-toggleable__label-arrow:before {color: black;}#sk-container-id-3 div.sk-toggleable__content {max-height: 0;max-width: 0;overflow: hidden;text-align: left;background-color: #f0f8ff;}#sk-container-id-3 div.sk-toggleable__content pre {margin: 0.2em;color: black;border-radius: 0.25em;background-color: #f0f8ff;}#sk-container-id-3 input.sk-toggleable__control:checked~div.sk-toggleable__content {max-height: 200px;max-width: 100%;overflow: auto;}#sk-container-id-3 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {content: "▾";}#sk-container-id-3 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-3 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-3 input.sk-hidden--visually {border: 0;clip: rect(1px 1px 1px 1px);clip: rect(1px, 1px, 1px, 1px);height: 1px;margin: -1px;overflow: hidden;padding: 0;position: absolute;width: 1px;}#sk-container-id-3 div.sk-estimator {font-family: monospace;background-color: #f0f8ff;border: 1px dotted black;border-radius: 0.25em;box-sizing: border-box;margin-bottom: 0.5em;}#sk-container-id-3 div.sk-estimator:hover {background-color: #d4ebff;}#sk-container-id-3 div.sk-parallel-item::after {content: "";width: 100%;border-bottom: 1px solid gray;flex-grow: 1;}#sk-container-id-3 div.sk-label:hover label.sk-toggleable__label {background-color: #d4ebff;}#sk-container-id-3 div.sk-serial::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: 0;}#sk-container-id-3 div.sk-serial {display: flex;flex-direction: column;align-items: center;background-color: white;padding-right: 0.2em;padding-left: 0.2em;position: relative;}#sk-container-id-3 div.sk-item {position: relative;z-index: 1;}#sk-container-id-3 div.sk-parallel {display: flex;align-items: stretch;justify-content: center;background-color: white;position: relative;}#sk-container-id-3 div.sk-item::before, #sk-container-id-3 div.sk-parallel-item::before {content: "";position: absolute;border-left: 1px solid gray;box-sizing: border-box;top: 0;bottom: 0;left: 50%;z-index: -1;}#sk-container-id-3 div.sk-parallel-item {display: flex;flex-direction: column;z-index: 1;position: relative;background-color: white;}#sk-container-id-3 div.sk-parallel-item:first-child::after {align-self: flex-end;width: 50%;}#sk-container-id-3 div.sk-parallel-item:last-child::after {align-self: flex-start;width: 50%;}#sk-container-id-3 div.sk-parallel-item:only-child::after {width: 0;}#sk-container-id-3 div.sk-dashed-wrapped {border: 1px dashed gray;margin: 0 0.4em 0.5em 0.4em;box-sizing: border-box;padding-bottom: 0.4em;background-color: white;}#sk-container-id-3 div.sk-label label {font-family: monospace;font-weight: bold;display: inline-block;line-height: 1.2em;}#sk-container-id-3 div.sk-label-container {text-align: center;}#sk-container-id-3 div.sk-container {/* jupyter's `normalize.less` sets `[hidden] { display: none; }` but bootstrap.min.css set `[hidden] { display: none !important; }` so we also need the `!important` here to be able to override the default hidden behavior on the sphinx rendered scikit-learn.org. See: https://github.com/scikit-learn/scikit-learn/issues/21755 */display: inline-block !important;position: relative;}#sk-container-id-3 div.sk-text-repr-fallback {display: none;}</style><div id="sk-container-id-3" class="sk-top-container"><div class="sk-text-repr-fallback"><pre>GradientBoostingClassifier()</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item"><div class="sk-estimator sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-3" type="checkbox" checked><label for="sk-estimator-id-3" class="sk-toggleable__label sk-toggleable__label-arrow">GradientBoostingClassifier</label><div class="sk-toggleable__content"><pre>GradientBoostingClassifier()</pre></div></div></div></div></div>




```python
htahmin=h.predict(x_test)
```


```python
accuracy_score(y_test,htahmin)
```




    0.7142857142857143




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
gb= GradientBoostingClassifier()
kn= KNeighborsClassifier()
ab= AdaBoostClassifier()
mn= MultinomialNB()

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
      <th>Accuracy</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>GradientBoostingClassifier</th>
      <td>0.50</td>
      <td>0.50</td>
      <td>0.50</td>
      <td>0.50</td>
    </tr>
    <tr>
      <th>DecisionTreeClassifier</th>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
    </tr>
    <tr>
      <th>RandomForestClassifier</th>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
    </tr>
    <tr>
      <th>KNeighborsClassifier</th>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
      <td>0.45</td>
    </tr>
    <tr>
      <th>BernoulliNB</th>
      <td>0.40</td>
      <td>0.40</td>
      <td>0.40</td>
      <td>0.40</td>
    </tr>
    <tr>
      <th>MultinomialNB</th>
      <td>0.40</td>
      <td>0.40</td>
      <td>0.40</td>
      <td>0.40</td>
    </tr>
    <tr>
      <th>LogisticRegression</th>
      <td>0.35</td>
      <td>0.35</td>
      <td>0.35</td>
      <td>0.35</td>
    </tr>
    <tr>
      <th>AdaBoostClassifier</th>
      <td>0.35</td>
      <td>0.35</td>
      <td>0.35</td>
      <td>0.35</td>
    </tr>
  </tbody>
</table>
</div>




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
    



```python

```
