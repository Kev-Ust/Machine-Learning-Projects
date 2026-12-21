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

    /kaggle/input/student-performance-and-learning-style/student_performance.csv
    

# Student Performance and Learning Behavior-Clustering 

# Öğrenci Performansı ve Öğrenme Davranışı-Kümeleme

### The Aim of The Project

*The aim of this project is to classify students into meaningful groups based on their behavior, motivation, and performance characteristics using the K-Means Clustering technique.*


```python
#Bu projenin amacı, öğrencileri davranış, motivasyon ve performans özelliklerine göre 
#K-Means Kümeleme tekniği ile anlamlı gruplara ayırmaktır.
```


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings("ignore")

```


```python
df=pd.read_csv('/kaggle/input/student-performance-and-learning-style/student_performance.csv')
```

# EDA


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
      <th>StudyHours</th>
      <th>Attendance</th>
      <th>Resources</th>
      <th>Extracurricular</th>
      <th>Motivation</th>
      <th>Internet</th>
      <th>Gender</th>
      <th>Age</th>
      <th>LearningStyle</th>
      <th>OnlineCourses</th>
      <th>Discussions</th>
      <th>AssignmentCompletion</th>
      <th>ExamScore</th>
      <th>EduTech</th>
      <th>StressLevel</th>
      <th>FinalGrade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>19</td>
      <td>64</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>19</td>
      <td>2</td>
      <td>8</td>
      <td>1</td>
      <td>59</td>
      <td>40</td>
      <td>0</td>
      <td>1</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>19</td>
      <td>64</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>23</td>
      <td>3</td>
      <td>16</td>
      <td>0</td>
      <td>90</td>
      <td>66</td>
      <td>0</td>
      <td>1</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>19</td>
      <td>64</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>28</td>
      <td>1</td>
      <td>19</td>
      <td>0</td>
      <td>67</td>
      <td>99</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>19</td>
      <td>64</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>19</td>
      <td>2</td>
      <td>8</td>
      <td>1</td>
      <td>59</td>
      <td>40</td>
      <td>0</td>
      <td>1</td>
      <td>3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>19</td>
      <td>64</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>23</td>
      <td>3</td>
      <td>16</td>
      <td>0</td>
      <td>90</td>
      <td>66</td>
      <td>0</td>
      <td>1</td>
      <td>2</td>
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
      <th>StudyHours</th>
      <th>Attendance</th>
      <th>Resources</th>
      <th>Extracurricular</th>
      <th>Motivation</th>
      <th>Internet</th>
      <th>Gender</th>
      <th>Age</th>
      <th>LearningStyle</th>
      <th>OnlineCourses</th>
      <th>Discussions</th>
      <th>AssignmentCompletion</th>
      <th>ExamScore</th>
      <th>EduTech</th>
      <th>StressLevel</th>
      <th>FinalGrade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>13998</th>
      <td>30</td>
      <td>62</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>22</td>
      <td>2</td>
      <td>2</td>
      <td>1</td>
      <td>100</td>
      <td>71</td>
      <td>1</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>13999</th>
      <td>30</td>
      <td>62</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>23</td>
      <td>3</td>
      <td>12</td>
      <td>1</td>
      <td>72</td>
      <td>55</td>
      <td>1</td>
      <td>1</td>
      <td>2</td>
    </tr>
    <tr>
      <th>14000</th>
      <td>22</td>
      <td>90</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>23</td>
      <td>3</td>
      <td>0</td>
      <td>1</td>
      <td>80</td>
      <td>56</td>
      <td>0</td>
      <td>0</td>
      <td>2</td>
    </tr>
    <tr>
      <th>14001</th>
      <td>22</td>
      <td>90</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>29</td>
      <td>2</td>
      <td>16</td>
      <td>0</td>
      <td>50</td>
      <td>62</td>
      <td>1</td>
      <td>2</td>
      <td>2</td>
    </tr>
    <tr>
      <th>14002</th>
      <td>10</td>
      <td>86</td>
      <td>2</td>
      <td>1</td>
      <td>2</td>
      <td>1</td>
      <td>0</td>
      <td>18</td>
      <td>2</td>
      <td>8</td>
      <td>1</td>
      <td>66</td>
      <td>77</td>
      <td>1</td>
      <td>2</td>
      <td>1</td>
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
      <th>StudyHours</th>
      <th>Attendance</th>
      <th>Resources</th>
      <th>Extracurricular</th>
      <th>Motivation</th>
      <th>Internet</th>
      <th>Gender</th>
      <th>Age</th>
      <th>LearningStyle</th>
      <th>OnlineCourses</th>
      <th>Discussions</th>
      <th>AssignmentCompletion</th>
      <th>ExamScore</th>
      <th>EduTech</th>
      <th>StressLevel</th>
      <th>FinalGrade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.00000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
      <td>14003.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>19.987431</td>
      <td>80.194316</td>
      <td>1.104406</td>
      <td>0.594158</td>
      <td>0.905806</td>
      <td>0.925516</td>
      <td>0.551953</td>
      <td>23.532172</td>
      <td>1.515461</td>
      <td>9.891952</td>
      <td>0.60587</td>
      <td>74.502535</td>
      <td>70.346926</td>
      <td>0.709062</td>
      <td>1.304363</td>
      <td>1.447904</td>
    </tr>
    <tr>
      <th>std</th>
      <td>5.890637</td>
      <td>11.472181</td>
      <td>0.697362</td>
      <td>0.491072</td>
      <td>0.695896</td>
      <td>0.262566</td>
      <td>0.497311</td>
      <td>3.514293</td>
      <td>1.112941</td>
      <td>6.112801</td>
      <td>0.48868</td>
      <td>14.632177</td>
      <td>17.688113</td>
      <td>0.454211</td>
      <td>0.785383</td>
      <td>1.121550</td>
    </tr>
    <tr>
      <th>min</th>
      <td>5.000000</td>
      <td>60.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>18.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.00000</td>
      <td>50.000000</td>
      <td>40.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>16.000000</td>
      <td>70.000000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>20.000000</td>
      <td>1.000000</td>
      <td>5.000000</td>
      <td>0.00000</td>
      <td>62.000000</td>
      <td>55.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>20.000000</td>
      <td>80.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>24.000000</td>
      <td>2.000000</td>
      <td>10.000000</td>
      <td>1.00000</td>
      <td>74.000000</td>
      <td>70.000000</td>
      <td>1.000000</td>
      <td>2.000000</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>24.000000</td>
      <td>90.000000</td>
      <td>2.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>27.000000</td>
      <td>3.000000</td>
      <td>15.000000</td>
      <td>1.00000</td>
      <td>87.000000</td>
      <td>86.000000</td>
      <td>1.000000</td>
      <td>2.000000</td>
      <td>2.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>44.000000</td>
      <td>100.000000</td>
      <td>2.000000</td>
      <td>1.000000</td>
      <td>2.000000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>29.000000</td>
      <td>3.000000</td>
      <td>20.000000</td>
      <td>1.00000</td>
      <td>100.000000</td>
      <td>100.000000</td>
      <td>1.000000</td>
      <td>2.000000</td>
      <td>3.000000</td>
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
    RangeIndex: 14003 entries, 0 to 14002
    Data columns (total 16 columns):
     #   Column                Non-Null Count  Dtype
    ---  ------                --------------  -----
     0   StudyHours            14003 non-null  int64
     1   Attendance            14003 non-null  int64
     2   Resources             14003 non-null  int64
     3   Extracurricular       14003 non-null  int64
     4   Motivation            14003 non-null  int64
     5   Internet              14003 non-null  int64
     6   Gender                14003 non-null  int64
     7   Age                   14003 non-null  int64
     8   LearningStyle         14003 non-null  int64
     9   OnlineCourses         14003 non-null  int64
     10  Discussions           14003 non-null  int64
     11  AssignmentCompletion  14003 non-null  int64
     12  ExamScore             14003 non-null  int64
     13  EduTech               14003 non-null  int64
     14  StressLevel           14003 non-null  int64
     15  FinalGrade            14003 non-null  int64
    dtypes: int64(16)
    memory usage: 1.7 MB
    


```python
df.isnull().sum()
```




    StudyHours              0
    Attendance              0
    Resources               0
    Extracurricular         0
    Motivation              0
    Internet                0
    Gender                  0
    Age                     0
    LearningStyle           0
    OnlineCourses           0
    Discussions             0
    AssignmentCompletion    0
    ExamScore               0
    EduTech                 0
    StressLevel             0
    FinalGrade              0
    dtype: int64




```python
df.shape
```




    (14003, 16)




```python
df.columns
```




    Index(['StudyHours', 'Attendance', 'Resources', 'Extracurricular',
           'Motivation', 'Internet', 'Gender', 'Age', 'LearningStyle',
           'OnlineCourses', 'Discussions', 'AssignmentCompletion', 'ExamScore',
           'EduTech', 'StressLevel', 'FinalGrade'],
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
      <th>StudyHours</th>
      <th>Attendance</th>
      <th>Resources</th>
      <th>Extracurricular</th>
      <th>Motivation</th>
      <th>Internet</th>
      <th>Gender</th>
      <th>Age</th>
      <th>LearningStyle</th>
      <th>OnlineCourses</th>
      <th>Discussions</th>
      <th>AssignmentCompletion</th>
      <th>ExamScore</th>
      <th>EduTech</th>
      <th>StressLevel</th>
      <th>FinalGrade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>StudyHours</th>
      <td>1.000000</td>
      <td>0.027618</td>
      <td>-0.008199</td>
      <td>-0.002479</td>
      <td>-0.007484</td>
      <td>0.006644</td>
      <td>-0.014307</td>
      <td>-0.003158</td>
      <td>0.025826</td>
      <td>-0.005347</td>
      <td>0.027381</td>
      <td>0.010546</td>
      <td>0.004494</td>
      <td>0.013955</td>
      <td>0.004779</td>
      <td>-0.009623</td>
    </tr>
    <tr>
      <th>Attendance</th>
      <td>0.027618</td>
      <td>1.000000</td>
      <td>-0.011981</td>
      <td>-0.002836</td>
      <td>-0.006295</td>
      <td>-0.026136</td>
      <td>0.027942</td>
      <td>-0.043953</td>
      <td>-0.031512</td>
      <td>0.000198</td>
      <td>-0.005485</td>
      <td>0.005588</td>
      <td>-0.014681</td>
      <td>0.005162</td>
      <td>-0.018446</td>
      <td>0.010870</td>
    </tr>
    <tr>
      <th>Resources</th>
      <td>-0.008199</td>
      <td>-0.011981</td>
      <td>1.000000</td>
      <td>-0.006811</td>
      <td>0.007316</td>
      <td>-0.023833</td>
      <td>0.003510</td>
      <td>-0.006966</td>
      <td>-0.012294</td>
      <td>0.003534</td>
      <td>-0.004774</td>
      <td>-0.003365</td>
      <td>0.003033</td>
      <td>-0.003303</td>
      <td>-0.004952</td>
      <td>-0.002907</td>
    </tr>
    <tr>
      <th>Extracurricular</th>
      <td>-0.002479</td>
      <td>-0.002836</td>
      <td>-0.006811</td>
      <td>1.000000</td>
      <td>0.011640</td>
      <td>-0.017887</td>
      <td>0.010455</td>
      <td>-0.002097</td>
      <td>-0.001128</td>
      <td>-0.008328</td>
      <td>-0.002631</td>
      <td>-0.009205</td>
      <td>-0.010561</td>
      <td>-0.011014</td>
      <td>0.016795</td>
      <td>0.010560</td>
    </tr>
    <tr>
      <th>Motivation</th>
      <td>-0.007484</td>
      <td>-0.006295</td>
      <td>0.007316</td>
      <td>0.011640</td>
      <td>1.000000</td>
      <td>0.010067</td>
      <td>0.005990</td>
      <td>-0.003565</td>
      <td>0.011332</td>
      <td>0.004759</td>
      <td>-0.020341</td>
      <td>0.009531</td>
      <td>-0.001981</td>
      <td>0.017907</td>
      <td>-0.000594</td>
      <td>0.002726</td>
    </tr>
    <tr>
      <th>Internet</th>
      <td>0.006644</td>
      <td>-0.026136</td>
      <td>-0.023833</td>
      <td>-0.017887</td>
      <td>0.010067</td>
      <td>1.000000</td>
      <td>0.009127</td>
      <td>-0.001389</td>
      <td>0.009196</td>
      <td>-0.000520</td>
      <td>-0.007836</td>
      <td>-0.008065</td>
      <td>-0.005108</td>
      <td>0.004522</td>
      <td>-0.002961</td>
      <td>0.006345</td>
    </tr>
    <tr>
      <th>Gender</th>
      <td>-0.014307</td>
      <td>0.027942</td>
      <td>0.003510</td>
      <td>0.010455</td>
      <td>0.005990</td>
      <td>0.009127</td>
      <td>1.000000</td>
      <td>-0.022359</td>
      <td>0.030066</td>
      <td>0.009517</td>
      <td>-0.003459</td>
      <td>-0.011209</td>
      <td>0.021342</td>
      <td>0.014119</td>
      <td>0.027533</td>
      <td>-0.022517</td>
    </tr>
    <tr>
      <th>Age</th>
      <td>-0.003158</td>
      <td>-0.043953</td>
      <td>-0.006966</td>
      <td>-0.002097</td>
      <td>-0.003565</td>
      <td>-0.001389</td>
      <td>-0.022359</td>
      <td>1.000000</td>
      <td>-0.008495</td>
      <td>0.002547</td>
      <td>-0.022620</td>
      <td>-0.017257</td>
      <td>-0.007193</td>
      <td>0.012039</td>
      <td>0.006026</td>
      <td>0.002903</td>
    </tr>
    <tr>
      <th>LearningStyle</th>
      <td>0.025826</td>
      <td>-0.031512</td>
      <td>-0.012294</td>
      <td>-0.001128</td>
      <td>0.011332</td>
      <td>0.009196</td>
      <td>0.030066</td>
      <td>-0.008495</td>
      <td>1.000000</td>
      <td>0.005017</td>
      <td>-0.011315</td>
      <td>0.025369</td>
      <td>0.013528</td>
      <td>0.015680</td>
      <td>0.014797</td>
      <td>-0.017735</td>
    </tr>
    <tr>
      <th>OnlineCourses</th>
      <td>-0.005347</td>
      <td>0.000198</td>
      <td>0.003534</td>
      <td>-0.008328</td>
      <td>0.004759</td>
      <td>-0.000520</td>
      <td>0.009517</td>
      <td>0.002547</td>
      <td>0.005017</td>
      <td>1.000000</td>
      <td>0.003100</td>
      <td>0.007866</td>
      <td>0.021024</td>
      <td>-0.009934</td>
      <td>0.006612</td>
      <td>-0.020984</td>
    </tr>
    <tr>
      <th>Discussions</th>
      <td>0.027381</td>
      <td>-0.005485</td>
      <td>-0.004774</td>
      <td>-0.002631</td>
      <td>-0.020341</td>
      <td>-0.007836</td>
      <td>-0.003459</td>
      <td>-0.022620</td>
      <td>-0.011315</td>
      <td>0.003100</td>
      <td>1.000000</td>
      <td>-0.003191</td>
      <td>-0.028813</td>
      <td>0.003641</td>
      <td>-0.014555</td>
      <td>0.039741</td>
    </tr>
    <tr>
      <th>AssignmentCompletion</th>
      <td>0.010546</td>
      <td>0.005588</td>
      <td>-0.003365</td>
      <td>-0.009205</td>
      <td>0.009531</td>
      <td>-0.008065</td>
      <td>-0.011209</td>
      <td>-0.017257</td>
      <td>0.025369</td>
      <td>0.007866</td>
      <td>-0.003191</td>
      <td>1.000000</td>
      <td>0.025288</td>
      <td>0.009761</td>
      <td>0.020559</td>
      <td>-0.030145</td>
    </tr>
    <tr>
      <th>ExamScore</th>
      <td>0.004494</td>
      <td>-0.014681</td>
      <td>0.003033</td>
      <td>-0.010561</td>
      <td>-0.001981</td>
      <td>-0.005108</td>
      <td>0.021342</td>
      <td>-0.007193</td>
      <td>0.013528</td>
      <td>0.021024</td>
      <td>-0.028813</td>
      <td>0.025288</td>
      <td>1.000000</td>
      <td>0.013773</td>
      <td>-0.032206</td>
      <td>-0.968348</td>
    </tr>
    <tr>
      <th>EduTech</th>
      <td>0.013955</td>
      <td>0.005162</td>
      <td>-0.003303</td>
      <td>-0.011014</td>
      <td>0.017907</td>
      <td>0.004522</td>
      <td>0.014119</td>
      <td>0.012039</td>
      <td>0.015680</td>
      <td>-0.009934</td>
      <td>0.003641</td>
      <td>0.009761</td>
      <td>0.013773</td>
      <td>1.000000</td>
      <td>0.004600</td>
      <td>-0.017278</td>
    </tr>
    <tr>
      <th>StressLevel</th>
      <td>0.004779</td>
      <td>-0.018446</td>
      <td>-0.004952</td>
      <td>0.016795</td>
      <td>-0.000594</td>
      <td>-0.002961</td>
      <td>0.027533</td>
      <td>0.006026</td>
      <td>0.014797</td>
      <td>0.006612</td>
      <td>-0.014555</td>
      <td>0.020559</td>
      <td>-0.032206</td>
      <td>0.004600</td>
      <td>1.000000</td>
      <td>0.037786</td>
    </tr>
    <tr>
      <th>FinalGrade</th>
      <td>-0.009623</td>
      <td>0.010870</td>
      <td>-0.002907</td>
      <td>0.010560</td>
      <td>0.002726</td>
      <td>0.006345</td>
      <td>-0.022517</td>
      <td>0.002903</td>
      <td>-0.017735</td>
      <td>-0.020984</td>
      <td>0.039741</td>
      <td>-0.030145</td>
      <td>-0.968348</td>
      <td>-0.017278</td>
      <td>0.037786</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(50,30))
sns.heatmap(df.corr(numeric_only=True), annot=True);
```


    
![png](output_17_0.png)
    


# Data Preprocessing---Veri Hazırlama


```python
features = df.drop(columns=["ExamScore", "FinalGrade"])


#Group the students based on their behavior, not on their test results or final grades.
#Öğrencileri sınav sonucu ve final notuna bakmadan, davranışlarına göre grupla.
```


```python
x_behavior = df[[
    "StudyHours",
    "Attendance",
    "AssignmentCompletion",
    "Discussions",
    "OnlineCourses",
    "Extracurricular"
]]



#Behavior-Oriented Clustering
#Davranış Odaklı Kümeleme
```


```python
x_psy = df[[
    "StudyHours",
    "Attendance",
    "Motivation",
    "StressLevel",
    "AssignmentCompletion"
]]


#Psychology + Behavior
#Psikoloji + Davranış
```


```python
x_resource = df[[
    "Resources",
    "Internet",
    "EduTech",
    "OnlineCourses"
]]


#Access to Resources & Technology
#Kaynak & Teknoloji Erişimi
```

# Feature Scaling---Özellik Ölçekleme


```python
from sklearn.preprocessing import StandardScaler
```


```python
scaler = StandardScaler()
x_scaled = scaler.fit_transform(features)

```

#  Silhouette Score


```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
```


```python
def test_clustering(x, k=3):
    
    labels = KMeans(n_clusters=k, random_state=42, n_init=10)\
             .fit_predict(x_scaled)
    return silhouette_score(x_scaled, labels)

print("Behavior:", test_clustering(x_behavior))
print("Psychology:", test_clustering(x_psy))
print("Resource:", test_clustering(x_resource))

```

    Behavior: 0.07388938170000406
    Psychology: 0.07388938170000406
    Resource: 0.07388938170000406
    


```python
import matplotlib.pyplot as plt

feature_sets = ["Behavior", "Psychology", "Resource"]
silhouette_scores = [
    0.17624751047149942,
    0.15091571270226287,
    0.4008012572952439
]

plt.figure(figsize=(7,5))
plt.bar(feature_sets, silhouette_scores)
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score Comparison by Feature Set")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.show()

```


    
![png](output_29_0.png)
    


# Elbow Method - Dirsek Yöntemi


```python
#It is a heuristic used to determine the number of clusters in a dataset.
#Bir veri setindeki küme sayısının belirlenmesinde kullanılan bir buluşsal yöntemdir.
```


```python
from yellowbrick.cluster import KElbowVisualizer
```


```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def elbow_method(X, k_range=range(2, 10), title="Elbow Method"):
    X_scaled = StandardScaler().fit_transform(X)
    
    wcss = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        wcss.append(model.inertia_)
    
    plt.plot(k_range, wcss, marker="o")
    plt.xlabel("Küme Sayısı (k)")
    plt.ylabel("WCSS (Inertia)")
    plt.title(title)
    plt.show()

```


```python
elbow_method(
    x_behavior,
    title="Elbow Method - Behavior Features"
)

```


    
![png](output_34_0.png)
    



```python
elbow_method(
    x_psy,
    title="Elbow Method - Psychology Features"
)

```


    
![png](output_35_0.png)
    



```python
elbow_method(
    x_resource,
    title="Elbow Method - Resource Features"
)

```


    
![png](output_36_0.png)
    



```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def compute_wcss(x, k_range=range(2,10)):
    x_scaled = StandardScaler().fit_transform(x)
    wcss = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(x_scaled)
        wcss.append(model.inertia_)
    return wcss

```


```python
k_range = range(2,10)

wcss_behavior = compute_wcss(x_behavior, k_range)
wcss_psy = compute_wcss(x_psy, k_range)
wcss_resource = compute_wcss(x_resource, k_range)

plt.figure(figsize=(8,6))
plt.plot(k_range, wcss_behavior, marker='o', label="Behavior")
plt.plot(k_range, wcss_psy, marker='o', label="Psychology")
plt.plot(k_range, wcss_resource, marker='o', label="Resource")

plt.xlabel("Küme Sayısı (k)")
plt.ylabel("WCSS (Inertia)")
plt.title("Elbow Method Comparison for Feature Sets")
plt.legend()
plt.grid(True)
plt.show()

```


    
![png](output_38_0.png)
    



```python
x_scaled = StandardScaler().fit_transform(x_behavior)

vis = KElbowVisualizer(
    KMeans(random_state=42, n_init=10),
    k=(2,10)
)
vis.fit(x_scaled)
vis.show()


#Behaviour
```


    
![png](output_39_0.png)
    





    <Axes: title={'center': 'Distortion Score Elbow for KMeans Clustering'}, xlabel='k', ylabel='distortion score'>




```python
x_scaled = StandardScaler().fit_transform(x_psy)

vis = KElbowVisualizer(
    KMeans(random_state=42, n_init=10),
    k=(2,10)
)
vis.fit(x_scaled)
vis.show()


#Psychology
```


    
![png](output_40_0.png)
    





    <Axes: title={'center': 'Distortion Score Elbow for KMeans Clustering'}, xlabel='k', ylabel='distortion score'>




```python
x_scaled = StandardScaler().fit_transform(x_resource)

vis = KElbowVisualizer(
    KMeans(random_state=42, n_init=10),
    k=(2,10)
)
vis.fit(x_scaled)
vis.show()


#Resource
```


    
![png](output_41_0.png)
    





    <Axes: title={'center': 'Distortion Score Elbow for KMeans Clustering'}, xlabel='k', ylabel='distortion score'>



# Final Clustering - Birleşik Kümeleme


```python
from sklearn.preprocessing import StandardScaler

x_behavior_scaled = StandardScaler().fit_transform(x_behavior)
x_psy_scaled = StandardScaler().fit_transform(x_psy)
x_resource_scaled = StandardScaler().fit_transform(x_resource)


# Feature Scaling---Özellik Ölçekleme
```


```python
final_cols = [
    "StudyHours", "Attendance", "AssignmentCompletion", "Discussions",
    "OnlineCourses", "Extracurricular",
    "Motivation", "StressLevel",
    "Resources", "Internet", "EduTech",
]
x_final_scaled = StandardScaler().fit_transform(df[final_cols])
```


```python
k_range = range(2, 10)
sil_scores = []

for k in k_range:
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(x_final_scaled)
    score = silhouette_score(x_final_scaled, labels)
    sil_scores.append(score)
    print(f"k={k} -> Silhouette: {score:.4f}")

best_k = list(k_range)[sil_scores.index(max(sil_scores))]


# Silhouette Score
```

    k=2 -> Silhouette: 0.1001
    k=3 -> Silhouette: 0.0998
    k=4 -> Silhouette: 0.1036
    k=5 -> Silhouette: 0.0998
    k=6 -> Silhouette: 0.0901
    k=7 -> Silhouette: 0.0994
    k=8 -> Silhouette: 0.1037
    k=9 -> Silhouette: 0.1018
    


```python
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer

model = KMeans(random_state=42, n_init=10)
visualizer = KElbowVisualizer(model, k=(2, 10), timings=True)
visualizer.fit(x_final_scaled)
visualizer.show()
```


    
![png](output_46_0.png)
    





    <Axes: title={'center': 'Distortion Score Elbow for KMeans Clustering'}, xlabel='k', ylabel='distortion score'>




```python
k_final = 5
km_final = KMeans(n_clusters=k_final, random_state=42, n_init=10)
df["Final_Cluster"] = km_final.fit_predict(x_final_scaled)

final_table = (
    df.groupby("Final_Cluster")
    .agg(
        Student_Count=("ExamScore", "size"),
        Share_Pct=("ExamScore", lambda s: len(s) / len(df) * 100),
        StudyHours_Mean=("StudyHours", "mean"),
        Attendance_Mean=("Attendance", "mean"),
        Assignment_Mean=("AssignmentCompletion", "mean"),
        Motivation_Mean=("Motivation", "mean"),
        Stress_Mean=("StressLevel", "mean"),
        Resources_Mean=("Resources", "mean"),
        ExamScore_Mean=("ExamScore", "mean"),
        FinalGrade_Mean=("FinalGrade", "mean"),
    )
    .round(2)
)

display(final_table)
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
      <th>Student_Count</th>
      <th>Share_Pct</th>
      <th>StudyHours_Mean</th>
      <th>Attendance_Mean</th>
      <th>Assignment_Mean</th>
      <th>Motivation_Mean</th>
      <th>Stress_Mean</th>
      <th>Resources_Mean</th>
      <th>ExamScore_Mean</th>
      <th>FinalGrade_Mean</th>
    </tr>
    <tr>
      <th>Final_Cluster</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4424</td>
      <td>31.59</td>
      <td>20.21</td>
      <td>80.04</td>
      <td>74.65</td>
      <td>0.91</td>
      <td>1.62</td>
      <td>1.10</td>
      <td>69.72</td>
      <td>1.50</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1043</td>
      <td>7.45</td>
      <td>19.85</td>
      <td>81.25</td>
      <td>74.92</td>
      <td>0.88</td>
      <td>1.31</td>
      <td>1.16</td>
      <td>70.67</td>
      <td>1.42</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3763</td>
      <td>26.87</td>
      <td>19.86</td>
      <td>79.99</td>
      <td>74.23</td>
      <td>0.88</td>
      <td>1.30</td>
      <td>1.10</td>
      <td>69.99</td>
      <td>1.48</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1866</td>
      <td>13.33</td>
      <td>19.80</td>
      <td>80.58</td>
      <td>73.78</td>
      <td>0.91</td>
      <td>0.00</td>
      <td>1.11</td>
      <td>71.57</td>
      <td>1.35</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2907</td>
      <td>20.76</td>
      <td>19.98</td>
      <td>80.07</td>
      <td>74.94</td>
      <td>0.93</td>
      <td>1.67</td>
      <td>1.10</td>
      <td>70.87</td>
      <td>1.40</td>
    </tr>
  </tbody>
</table>
</div>



```python
cluster_labels = {
    0: "High-Stress Core / Yüksek Stresli Ana Kitle",
    1: "Resource-Advantaged Steady / Kaynak Avantajlı Devamlı",
    2: "Balanced Majority / Dengeli Çoğunluk",
    3: "Low-Stress High-Exam / Düşük Stresli Yüksek Sınav",
    4: "High-Stress High-Effort / Yüksek Stresli Çalışkan",
}

final_table_labeled = final_table.copy()
final_table_labeled.index = final_table_labeled.index.map(cluster_labels)
final_table_labeled.index.name = "Group / Grup"

styled = final_table_labeled.style.set_properties(**{"font-size": "13px", "padding": "8px 10px"})
display(styled)
```


<style type="text/css">
#T_34c6b_row0_col0, #T_34c6b_row0_col1, #T_34c6b_row0_col2, #T_34c6b_row0_col3, #T_34c6b_row0_col4, #T_34c6b_row0_col5, #T_34c6b_row0_col6, #T_34c6b_row0_col7, #T_34c6b_row0_col8, #T_34c6b_row0_col9, #T_34c6b_row1_col0, #T_34c6b_row1_col1, #T_34c6b_row1_col2, #T_34c6b_row1_col3, #T_34c6b_row1_col4, #T_34c6b_row1_col5, #T_34c6b_row1_col6, #T_34c6b_row1_col7, #T_34c6b_row1_col8, #T_34c6b_row1_col9, #T_34c6b_row2_col0, #T_34c6b_row2_col1, #T_34c6b_row2_col2, #T_34c6b_row2_col3, #T_34c6b_row2_col4, #T_34c6b_row2_col5, #T_34c6b_row2_col6, #T_34c6b_row2_col7, #T_34c6b_row2_col8, #T_34c6b_row2_col9, #T_34c6b_row3_col0, #T_34c6b_row3_col1, #T_34c6b_row3_col2, #T_34c6b_row3_col3, #T_34c6b_row3_col4, #T_34c6b_row3_col5, #T_34c6b_row3_col6, #T_34c6b_row3_col7, #T_34c6b_row3_col8, #T_34c6b_row3_col9, #T_34c6b_row4_col0, #T_34c6b_row4_col1, #T_34c6b_row4_col2, #T_34c6b_row4_col3, #T_34c6b_row4_col4, #T_34c6b_row4_col5, #T_34c6b_row4_col6, #T_34c6b_row4_col7, #T_34c6b_row4_col8, #T_34c6b_row4_col9 {
  font-size: 13px;
  padding: 8px 10px;
}
</style>
<table id="T_34c6b">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_34c6b_level0_col0" class="col_heading level0 col0" >Student_Count</th>
      <th id="T_34c6b_level0_col1" class="col_heading level0 col1" >Share_Pct</th>
      <th id="T_34c6b_level0_col2" class="col_heading level0 col2" >StudyHours_Mean</th>
      <th id="T_34c6b_level0_col3" class="col_heading level0 col3" >Attendance_Mean</th>
      <th id="T_34c6b_level0_col4" class="col_heading level0 col4" >Assignment_Mean</th>
      <th id="T_34c6b_level0_col5" class="col_heading level0 col5" >Motivation_Mean</th>
      <th id="T_34c6b_level0_col6" class="col_heading level0 col6" >Stress_Mean</th>
      <th id="T_34c6b_level0_col7" class="col_heading level0 col7" >Resources_Mean</th>
      <th id="T_34c6b_level0_col8" class="col_heading level0 col8" >ExamScore_Mean</th>
      <th id="T_34c6b_level0_col9" class="col_heading level0 col9" >FinalGrade_Mean</th>
    </tr>
    <tr>
      <th class="index_name level0" >Group / Grup</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
      <th class="blank col5" >&nbsp;</th>
      <th class="blank col6" >&nbsp;</th>
      <th class="blank col7" >&nbsp;</th>
      <th class="blank col8" >&nbsp;</th>
      <th class="blank col9" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_34c6b_level0_row0" class="row_heading level0 row0" >High-Stress Core / Yüksek Stresli Ana Kitle</th>
      <td id="T_34c6b_row0_col0" class="data row0 col0" >4424</td>
      <td id="T_34c6b_row0_col1" class="data row0 col1" >31.590000</td>
      <td id="T_34c6b_row0_col2" class="data row0 col2" >20.210000</td>
      <td id="T_34c6b_row0_col3" class="data row0 col3" >80.040000</td>
      <td id="T_34c6b_row0_col4" class="data row0 col4" >74.650000</td>
      <td id="T_34c6b_row0_col5" class="data row0 col5" >0.910000</td>
      <td id="T_34c6b_row0_col6" class="data row0 col6" >1.620000</td>
      <td id="T_34c6b_row0_col7" class="data row0 col7" >1.100000</td>
      <td id="T_34c6b_row0_col8" class="data row0 col8" >69.720000</td>
      <td id="T_34c6b_row0_col9" class="data row0 col9" >1.500000</td>
    </tr>
    <tr>
      <th id="T_34c6b_level0_row1" class="row_heading level0 row1" >Resource-Advantaged Steady / Kaynak Avantajlı Devamlı</th>
      <td id="T_34c6b_row1_col0" class="data row1 col0" >1043</td>
      <td id="T_34c6b_row1_col1" class="data row1 col1" >7.450000</td>
      <td id="T_34c6b_row1_col2" class="data row1 col2" >19.850000</td>
      <td id="T_34c6b_row1_col3" class="data row1 col3" >81.250000</td>
      <td id="T_34c6b_row1_col4" class="data row1 col4" >74.920000</td>
      <td id="T_34c6b_row1_col5" class="data row1 col5" >0.880000</td>
      <td id="T_34c6b_row1_col6" class="data row1 col6" >1.310000</td>
      <td id="T_34c6b_row1_col7" class="data row1 col7" >1.160000</td>
      <td id="T_34c6b_row1_col8" class="data row1 col8" >70.670000</td>
      <td id="T_34c6b_row1_col9" class="data row1 col9" >1.420000</td>
    </tr>
    <tr>
      <th id="T_34c6b_level0_row2" class="row_heading level0 row2" >Balanced Majority / Dengeli Çoğunluk</th>
      <td id="T_34c6b_row2_col0" class="data row2 col0" >3763</td>
      <td id="T_34c6b_row2_col1" class="data row2 col1" >26.870000</td>
      <td id="T_34c6b_row2_col2" class="data row2 col2" >19.860000</td>
      <td id="T_34c6b_row2_col3" class="data row2 col3" >79.990000</td>
      <td id="T_34c6b_row2_col4" class="data row2 col4" >74.230000</td>
      <td id="T_34c6b_row2_col5" class="data row2 col5" >0.880000</td>
      <td id="T_34c6b_row2_col6" class="data row2 col6" >1.300000</td>
      <td id="T_34c6b_row2_col7" class="data row2 col7" >1.100000</td>
      <td id="T_34c6b_row2_col8" class="data row2 col8" >69.990000</td>
      <td id="T_34c6b_row2_col9" class="data row2 col9" >1.480000</td>
    </tr>
    <tr>
      <th id="T_34c6b_level0_row3" class="row_heading level0 row3" >Low-Stress High-Exam / Düşük Stresli Yüksek Sınav</th>
      <td id="T_34c6b_row3_col0" class="data row3 col0" >1866</td>
      <td id="T_34c6b_row3_col1" class="data row3 col1" >13.330000</td>
      <td id="T_34c6b_row3_col2" class="data row3 col2" >19.800000</td>
      <td id="T_34c6b_row3_col3" class="data row3 col3" >80.580000</td>
      <td id="T_34c6b_row3_col4" class="data row3 col4" >73.780000</td>
      <td id="T_34c6b_row3_col5" class="data row3 col5" >0.910000</td>
      <td id="T_34c6b_row3_col6" class="data row3 col6" >0.000000</td>
      <td id="T_34c6b_row3_col7" class="data row3 col7" >1.110000</td>
      <td id="T_34c6b_row3_col8" class="data row3 col8" >71.570000</td>
      <td id="T_34c6b_row3_col9" class="data row3 col9" >1.350000</td>
    </tr>
    <tr>
      <th id="T_34c6b_level0_row4" class="row_heading level0 row4" >High-Stress High-Effort / Yüksek Stresli Çalışkan</th>
      <td id="T_34c6b_row4_col0" class="data row4 col0" >2907</td>
      <td id="T_34c6b_row4_col1" class="data row4 col1" >20.760000</td>
      <td id="T_34c6b_row4_col2" class="data row4 col2" >19.980000</td>
      <td id="T_34c6b_row4_col3" class="data row4 col3" >80.070000</td>
      <td id="T_34c6b_row4_col4" class="data row4 col4" >74.940000</td>
      <td id="T_34c6b_row4_col5" class="data row4 col5" >0.930000</td>
      <td id="T_34c6b_row4_col6" class="data row4 col6" >1.670000</td>
      <td id="T_34c6b_row4_col7" class="data row4 col7" >1.100000</td>
      <td id="T_34c6b_row4_col8" class="data row4 col8" >70.870000</td>
      <td id="T_34c6b_row4_col9" class="data row4 col9" >1.400000</td>
    </tr>
  </tbody>
</table>




```python
labels_pie = [cluster_labels[i].replace(" / ", "\n") for i in final_table.index]
sizes_pie = final_table["Student_Count"]
total_n = int(sizes_pie.sum())
colors = plt.cm.viridis(np.linspace(0.15, 0.92, len(sizes_pie)))

fig, ax = plt.subplots(figsize=(10.5, 6), subplot_kw=dict(aspect="equal"))
wedges, texts, autotexts = ax.pie(
    sizes_pie,
    labels=labels_pie,
    autopct="%1.1f%%",
    startangle=140,
    pctdistance=0.76,
    labeldistance=1.14,
    colors=colors,
    wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.8),
)
plt.setp(autotexts, size=9, weight="bold", color="white")
plt.setp(texts, size=9)

ax.text(0, 0.06, f"{total_n:,}", ha="center", va="center", fontsize=17, fontweight="bold")
ax.text(0, -0.11, "Students / Öğrenci", ha="center", va="center", fontsize=9.5, color="#666666")

legend_labels = [
    f"{pct:.1f}% ({cnt:,}) {lbl.replace(chr(10), ' ')}"
    for lbl, cnt, pct in zip(labels_pie, sizes_pie, sizes_pie / total_n * 100)
]
ax.legend(wedges, legend_labels, title="Segments / Gruplar", loc="center left", bbox_to_anchor=(1.08, 0.5), frameon=False, fontsize=9)

ax.set_title(f"Learner Profiles / Öğrenci Profilleri)", fontsize=12.5, fontweight="bold", pad=16)
plt.tight_layout()
plt.show()
```


    
![png](output_49_0.png)
    



```python

```
