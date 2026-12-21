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
/kaggle/input/student-performance-and-learning-style/student_performance.csv
```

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

| | StudyHours | Attendance | Resources | Extracurricular | Motivation | Internet | Gender | Age | LearningStyle | OnlineCourses | Discussions | AssignmentCompletion | ExamScore | EduTech | StressLevel | FinalGrade |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 19 | 64 | 1 | 0 | 0 | 1 | 0 | 19 | 2 | 8 | 1 | 59 | 40 | 0 | 1 | 3 |
| **1** | 19 | 64 | 1 | 0 | 0 | 1 | 0 | 23 | 3 | 16 | 0 | 90 | 66 | 0 | 1 | 2 |
| **2** | 19 | 64 | 1 | 0 | 0 | 1 | 0 | 28 | 1 | 19 | 0 | 67 | 99 | 1 | 1 | 0 |
| **3** | 19 | 64 | 1 | 1 | 0 | 1 | 0 | 19 | 2 | 8 | 1 | 59 | 40 | 0 | 1 | 3 |
| **4** | 19 | 64 | 1 | 1 | 0 | 1 | 0 | 23 | 3 | 16 | 0 | 90 | 66 | 0 | 1 | 2 |

```python
df.tail()
```

| | StudyHours | Attendance | Resources | Extracurricular | Motivation | Internet | Gender | Age | LearningStyle | OnlineCourses | Discussions | AssignmentCompletion | ExamScore | EduTech | StressLevel | FinalGrade |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **13998** | 30 | 62 | 0 | 1 | 1 | 1 | 0 | 22 | 2 | 2 | 1 | 100 | 71 | 1 | 2 | 1 |
| **13999** | 30 | 62 | 0 | 1 | 1 | 1 | 0 | 23 | 3 | 12 | 1 | 72 | 55 | 1 | 1 | 2 |
| **14000** | 22 | 90 | 2 | 0 | 1 | 1 | 0 | 23 | 3 | 0 | 1 | 80 | 56 | 0 | 0 | 2 |
| **14001** | 22 | 90 | 2 | 0 | 1 | 1 | 0 | 29 | 2 | 16 | 0 | 50 | 62 | 1 | 2 | 2 |
| **14002** | 10 | 86 | 2 | 1 | 2 | 1 | 0 | 18 | 2 | 8 | 1 | 66 | 77 | 1 | 2 | 1 |

```python
df.describe()
```

| | StudyHours | Attendance | Resources | Extracurricular | Motivation | Internet | Gender | Age | LearningStyle | OnlineCourses | Discussions | AssignmentCompletion | ExamScore | EduTech | StressLevel | FinalGrade |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **count** | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.00000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 | 14003.000000 |
| **mean** | 19.987431 | 80.194316 | 1.104406 | 0.594158 | 0.905806 | 0.925516 | 0.551953 | 23.532172 | 1.515461 | 9.891952 | 0.60587 | 74.502535 | 70.346926 | 0.709062 | 1.304363 | 1.447904 |
| **std** | 5.890637 | 11.472181 | 0.697362 | 0.491072 | 0.695896 | 0.262566 | 0.497311 | 3.514293 | 1.112941 | 6.112801 | 0.48868 | 14.632177 | 17.688113 | 0.454211 | 0.785383 | 1.121550 |
| **min** | 5.000000 | 60.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 18.000000 | 0.000000 | 0.000000 | 0.00000 | 50.000000 | 40.000000 | 0.000000 | 0.000000 | 0.000000 |
| **25%** | 16.000000 | 70.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 20.000000 | 1.000000 | 5.000000 | 0.00000 | 62.000000 | 55.000000 | 0.000000 | 1.000000 | 0.000000 |
| **50%** | 20.000000 | 80.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 24.000000 | 2.000000 | 10.000000 | 1.00000 | 74.000000 | 70.000000 | 1.000000 | 2.000000 | 1.000000 |
| **75%** | 24.000000 | 90.000000 | 2.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 27.000000 | 3.000000 | 15.000000 | 1.00000 | 87.000000 | 86.000000 | 1.000000 | 2.000000 | 2.000000 |
| **max** | 44.000000 | 100.000000 | 2.000000 | 1.000000 | 2.000000 | 1.000000 | 1.000000 | 29.000000 | 3.000000 | 20.000000 | 1.00000 | 100.000000 | 100.000000 | 1.000000 | 2.000000 | 3.000000 |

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
```

```python
df.isnull().sum()
```

```text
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
```

```python
df.shape
```

```text
(14003, 16)
```

```python
df.columns
```

```text
Index(['StudyHours', 'Attendance', 'Resources', 'Extracurricular',
       'Motivation', 'Internet', 'Gender', 'Age', 'LearningStyle',
       'OnlineCourses', 'Discussions', 'AssignmentCompletion', 'ExamScore',
       'EduTech', 'StressLevel', 'FinalGrade'],
      dtype='object')
```

```python
df.corr(numeric_only=True)
```

| | StudyHours | Attendance | Resources | Extracurricular | Motivation | Internet | Gender | Age | LearningStyle | OnlineCourses | Discussions | AssignmentCompletion | ExamScore | EduTech | StressLevel | FinalGrade |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **StudyHours** | 1.000000 | 0.027618 | -0.008199 | -0.002479 | -0.007484 | 0.006644 | -0.014307 | -0.003158 | 0.025826 | -0.005347 | 0.027381 | 0.010546 | 0.004494 | 0.013955 | 0.004779 | -0.009623 |
| **Attendance** | 0.027618 | 1.000000 | -0.011981 | -0.002836 | -0.006295 | -0.026136 | 0.027942 | -0.043953 | -0.031512 | 0.000198 | -0.005485 | 0.005588 | -0.014681 | 0.005162 | -0.018446 | 0.010870 |
| **Resources** | -0.008199 | -0.011981 | 1.000000 | -0.006811 | 0.007316 | -0.023833 | 0.003510 | -0.006966 | -0.012294 | 0.003534 | -0.004774 | -0.003365 | 0.003033 | -0.003303 | -0.004952 | -0.002907 |
| **Extracurricular** | -0.002479 | -0.002836 | -0.006811 | 1.000000 | 0.011640 | -0.017887 | 0.010455 | -0.002097 | -0.001128 | -0.008328 | -0.002631 | -0.009205 | -0.010561 | -0.011014 | 0.016795 | 0.010560 |
| **Motivation** | -0.007484 | -0.006295 | 0.007316 | 0.011640 | 1.000000 | 0.010067 | 0.005990 | -0.003565 | 0.011332 | 0.004759 | -0.020341 | 0.009531 | -0.001981 | 0.017907 | -0.000594 | 0.002726 |
| **Internet** | 0.006644 | -0.026136 | -0.023833 | -0.017887 | 0.010067 | 1.000000 | 0.009127 | -0.001389 | 0.009196 | -0.000520 | -0.007836 | -0.008065 | -0.005108 | 0.004522 | -0.002961 | 0.006345 |
| **Gender** | -0.014307 | 0.027942 | 0.003510 | 0.010455 | 0.005990 | 0.009127 | 1.000000 | -0.022359 | 0.030066 | 0.009517 | -0.003459 | -0.011209 | 0.021342 | 0.014119 | 0.027533 | -0.022517 |
| **Age** | -0.003158 | -0.043953 | -0.006966 | -0.002097 | -0.003565 | -0.001389 | -0.022359 | 1.000000 | -0.008495 | 0.002547 | -0.022620 | -0.017257 | -0.007193 | 0.012039 | 0.006026 | 0.002903 |
| **LearningStyle** | 0.025826 | -0.031512 | -0.012294 | -0.001128 | 0.011332 | 0.009196 | 0.030066 | -0.008495 | 1.000000 | 0.005017 | -0.011315 | 0.025369 | 0.013528 | 0.015680 | 0.014797 | -0.017735 |
| **OnlineCourses** | -0.005347 | 0.000198 | 0.003534 | -0.008328 | 0.004759 | -0.000520 | 0.009517 | 0.002547 | 0.005017 | 1.000000 | 0.003100 | 0.007866 | 0.021024 | -0.009934 | 0.006612 | -0.020984 |
| **Discussions** | 0.027381 | -0.005485 | -0.004774 | -0.002631 | -0.020341 | -0.007836 | -0.003459 | -0.022620 | -0.011315 | 0.003100 | 1.000000 | -0.003191 | -0.028813 | 0.003641 | -0.014555 | 0.039741 |
| **AssignmentCompletion** | 0.010546 | 0.005588 | -0.003365 | -0.009205 | 0.009531 | -0.008065 | -0.011209 | -0.017257 | 0.025369 | 0.007866 | -0.003191 | 1.000000 | 0.025288 | 0.009761 | 0.020559 | -0.030145 |
| **ExamScore** | 0.004494 | -0.014681 | 0.003033 | -0.010561 | -0.001981 | -0.005108 | 0.021342 | -0.007193 | 0.013528 | 0.021024 | -0.028813 | 0.025288 | 1.000000 | 0.013773 | -0.032206 | -0.968348 |
| **EduTech** | 0.013955 | 0.005162 | -0.003303 | -0.011014 | 0.017907 | 0.004522 | 0.014119 | 0.012039 | 0.015680 | -0.009934 | 0.003641 | 0.009761 | 0.013773 | 1.000000 | 0.004600 | -0.017278 |
| **StressLevel** | 0.004779 | -0.018446 | -0.004952 | 0.016795 | -0.000594 | -0.002961 | 0.027533 | 0.006026 | 0.014797 | 0.006612 | -0.014555 | 0.020559 | -0.032206 | 0.004600 | 1.000000 | 0.037786 |
| **FinalGrade** | -0.009623 | 0.010870 | -0.002907 | 0.010560 | 0.002726 | 0.006345 | -0.022517 | 0.002903 | -0.017735 | -0.020984 | 0.039741 | -0.030145 | -0.968348 | -0.017278 | 0.037786 | 1.000000 |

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

```text
Behavior: 0.07388938170000406
Psychology: 0.07388938170000406
Resource: 0.07388938170000406
```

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

```text
<Axes: 'Distortion , Clustering'}, Elbow KMeans Score for title="{'center':" xlabel="k" ylabel="distortion score">
```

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

```text
<Axes: 'Distortion , Clustering'}, Elbow KMeans Score for title="{'center':" xlabel="k" ylabel="distortion score">
```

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

```text
<Axes: 'Distortion , Clustering'}, Elbow KMeans Score for title="{'center':" xlabel="k" ylabel="distortion score">
```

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

```text
k=2 -> Silhouette: 0.1001
k=3 -> Silhouette: 0.0998
k=4 -> Silhouette: 0.1036
k=5 -> Silhouette: 0.0998
k=6 -> Silhouette: 0.0901
k=7 -> Silhouette: 0.0994
k=8 -> Silhouette: 0.1037
k=9 -> Silhouette: 0.1018
```

```python
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer

model = KMeans(random_state=42, n_init=10)
visualizer = KElbowVisualizer(model, k=(2, 10), timings=True)
visualizer.fit(x_final_scaled)
visualizer.show()
```

![png](output_46_0.png)

```text
<Axes: 'Distortion , Clustering'}, Elbow KMeans Score for title="{'center':" xlabel="k" ylabel="distortion score">
```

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

| Final_Cluster | Student_Count | Share_Pct | StudyHours_Mean | Attendance_Mean | Assignment_Mean | Motivation_Mean | Stress_Mean | Resources_Mean | ExamScore_Mean | FinalGrade_Mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 4424 | 31.59 | 20.21 | 80.04 | 74.65 | 0.91 | 1.62 | 1.10 | 69.72 | 1.50 |
| **1** | 1043 | 7.45 | 19.85 | 81.25 | 74.92 | 0.88 | 1.31 | 1.16 | 70.67 | 1.42 |
| **2** | 3763 | 26.87 | 19.86 | 79.99 | 74.23 | 0.88 | 1.30 | 1.10 | 69.99 | 1.48 |
| **3** | 1866 | 13.33 | 19.80 | 80.58 | 73.78 | 0.91 | 0.00 | 1.11 | 71.57 | 1.35 |
| **4** | 2907 | 20.76 | 19.98 | 80.07 | 74.94 | 0.93 | 1.67 | 1.10 | 70.87 | 1.40 |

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

| Group / Grup | Student_Count | Share_Pct | StudyHours_Mean | Attendance_Mean | Assignment_Mean | Motivation_Mean | Stress_Mean | Resources_Mean | ExamScore_Mean | FinalGrade_Mean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **High-Stress Core / Yüksek Stresli Ana Kitle** | 4424 | 31.59 | 20.21 | 80.04 | 74.65 | 0.91 | 1.62 | 1.10 | 69.72 | 1.50 |
| **Resource-Advantaged Steady / Kaynak Avantajlı Devamlı** | 1043 | 7.45 | 19.85 | 81.25 | 74.92 | 0.88 | 1.31 | 1.16 | 70.67 | 1.42 |
| **Balanced Majority / Dengeli Çoğunluk** | 3763 | 26.87 | 19.86 | 79.99 | 74.23 | 0.88 | 1.30 | 1.10 | 69.99 | 1.48 |
| **Low-Stress High-Exam / Düşük Stresli Yüksek Sınav** | 1866 | 13.33 | 19.80 | 80.58 | 73.78 | 0.91 | 0.00 | 1.11 | 71.57 | 1.35 |
| **High-Stress High-Effort / Yüksek Stresli Çalışkan** | 2907 | 20.76 | 19.98 | 80.07 | 74.94 | 0.93 | 1.67 | 1.10 | 70.87 | 1.40 |
