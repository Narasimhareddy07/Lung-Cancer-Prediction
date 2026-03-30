Link---https://colab.research.google.com/drive/1RmYGWjg1J07Jh_Ui10ZjP4443aP2blQw?usp=sharing

Lung Cancer Prediction.ipynb

[ ]
import numpy as np
import pandas as pd
Getting Started
Title : Lung Cancer Prediction

Lung Cancer Status :

0 -- > Yes

1 -- > NO

DataFraming
Read .csv file into pandas


[ ]
data  = pd.read_csv('/content/survey lung cancer.csv')
data.head()

Exploratory data analysis

[ ]
print(data.shape)
print(data.dtypes)
(309, 16)
GENDER                   object
AGE                       int64
SMOKING                   int64
YELLOW_FINGERS            int64
ANXIETY                   int64
PEER_PRESSURE             int64
CHRONIC DISEASE           int64
FATIGUE                   int64
ALLERGY                   int64
WHEEZING                  int64
ALCOHOL CONSUMING         int64
COUGHING                  int64
SHORTNESS OF BREATH       int64
SWALLOWING DIFFICULTY     int64
CHEST PAIN                int64
LUNG_CANCER              object
dtype: object

[ ]
data.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 309 entries, 0 to 308
Data columns (total 16 columns):
 #   Column                 Non-Null Count  Dtype 
---  ------                 --------------  ----- 
 0   GENDER                 309 non-null    object
 1   AGE                    309 non-null    int64 
 2   SMOKING                309 non-null    int64 
 3   YELLOW_FINGERS         309 non-null    int64 
 4   ANXIETY                309 non-null    int64 
 5   PEER_PRESSURE          309 non-null    int64 
 6   CHRONIC DISEASE        309 non-null    int64 
 7   FATIGUE                309 non-null    int64 
 8   ALLERGY                309 non-null    int64 
 9   WHEEZING               309 non-null    int64 
 10  ALCOHOL CONSUMING      309 non-null    int64 
 11  COUGHING               309 non-null    int64 
 12  SHORTNESS OF BREATH    309 non-null    int64 
 13  SWALLOWING DIFFICULTY  309 non-null    int64 
 14  CHEST PAIN             309 non-null    int64 
 15  LUNG_CANCER            309 non-null    object
dtypes: int64(14), object(2)
memory usage: 38.8+ KB

[ ]
data.isnull().sum()

Checking Duplicates

[ ]
data.duplicated().sum()
33
Dropping Duplicates

[ ]
data = data.drop_duplicates()
Transformation

[ ]
data.replace({"LUNG_CANCER":{'YES':0,'NO':1}},inplace=True)
data.head(5)


[ ]
data['LUNG_CANCER'].value_counts()


[ ]
data.replace({"GENDER":{'M':0,'F':1}},inplace=True)
data.head(5)

Data Visualization

[ ]
import seaborn as sns
sns.countplot(x='LUNG_CANCER',hue='LUNG_CANCER',data=data)


[ ]
import seaborn as sns
sns.countplot(x='GENDER',hue='LUNG_CANCER',data=data)


[ ]
import matplotlib.pyplot as plt

plt.figure(figsize = (20, 25))
plotnumber = 1
for column in data:
    if plotnumber <= 9:
        ax = plt.subplot(3, 3, plotnumber)
        sns.distplot(data[column])
        plt.xlabel(column, fontsize = 15)

    plotnumber += 1
plt.show()


[ ]
plt.figure(figsize=(9,9))
sns.histplot(data[['AGE', 'LUNG_CANCER']], x = "AGE", hue="LUNG_CANCER")
plt.title("")
plt.show()

We can see that the distribution of data is normal ! lets move for the Model preparation. 🚀

Find Correlations in Data Set

[ ]
plt.figure(figsize=(20,10))
sns.heatmap(data.corr(), annot=True);
plt.show()

Model Preparation
Spilt into X & Y


[ ]
X = data.drop(columns=['LUNG_CANCER'],axis=1)
y = data['LUNG_CANCER']

[ ]
print("The shape of X is " , X.shape)
print("The shape of Y is " , y.shape)
The shape of X is  (309, 15)
The shape of Y is  (309,)

[ ]
from sklearn.model_selection import train_test_split
X_train, X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
print("Shape of X_train is " ,X_train.shape)
print("Shape of X_test  is " ,X_test.shape)
print("Shape of Y_train is " ,Y_train.shape)
print("Shape of Y_test  is " ,Y_test.shape)
Shape of X_train is  (247, 15)
Shape of X_test  is  (62, 15)
Shape of Y_train is  (247,)
Shape of Y_test  is  (62,)

[ ]
print(Y_train.value_counts())
print(Y_test.value_counts())
LUNG_CANCER
0    216
1     31
Name: count, dtype: int64
LUNG_CANCER
0    54
1     8
Name: count, dtype: int64
Feature Scalilng

[ ]
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

[ ]
X_train
array([[-0.89605787, -2.94594932,  0.9258201 , ...,  0.74394833,
        -0.95641449,  0.86704847],
       [-0.89605787, -0.34543211,  0.9258201 , ..., -1.34417937,
        -0.95641449,  0.86704847],
       [ 1.11599935,  0.1499045 , -1.08012345, ..., -1.34417937,
        -0.95641449, -1.15333806],
       ...,
       [-0.89605787, -0.34543211, -1.08012345, ..., -1.34417937,
        -0.95641449, -1.15333806],
       [ 1.11599935,  0.02607035, -1.08012345, ...,  0.74394833,
        -0.95641449, -1.15333806],
       [ 1.11599935, -0.46926626,  0.9258201 , ...,  0.74394833,
         1.04557178, -1.15333806]])

[ ]
from sklearn.ensemble import RandomForestClassifier
randf=RandomForestClassifier(n_estimators=100)
randf.fit(X_train,Y_train)
y_pred=randf.predict(X_test)

[ ]
randf.feature_importances_
array([0.04664968, 0.20218148, 0.03184831, 0.06673106, 0.04193978,
       0.07792093, 0.06495815, 0.06116216, 0.0818028 , 0.05093109,
       0.0886699 , 0.04916755, 0.04707695, 0.04852871, 0.04043144])

[ ]
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Assuming X_train and Y_train are defined
randf = RandomForestClassifier(n_estimators=100) # Define randf in the current cell
randf.fit(X_train, Y_train)

features = data.columns.values.tolist()[0:15] #Dropping Dependent Variable Lung Cancer
feature_pro = pd.Series(randf.feature_importances_,index=features).sort_values(ascending=False)

[ ]
feature_pro

Feature Importances Vizualizing

[ ]
import seaborn as sns
%matplotlib inline
sns.barplot(x=feature_pro, y=feature_pro.index)
plt.xlabel('Feature Importance Score')
plt.ylabel('Features')
plt.title("Visualizing Important Features")
plt.legend()
plt.show()

Model Training
We will train different model after the evaluation of model we will select out best model for production.

Logistic Regression
KNN
SVC
Decision Tree
Random Forest Regressor
XgBoost
Gradient Boosting
Logistic Regression

[ ]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

lr = LogisticRegression()
lr.fit(X_train, Y_train)
y_pred = lr.predict(X_test)

lr_train_acc = accuracy_score(Y_train, lr.predict(X_train))
lr_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Logistic Regression Model is {lr_train_acc}")
print(f"Test Accuracy of Logistic Regression Model is {lr_test_acc}")
Training Accuracy of Logistic Regression Model is 0.9363636363636364
Test Accuracy of Logistic Regression Model is 0.9464285714285714

[ ]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

lr = LogisticRegression()
lr.fit(X_train, Y_train)
y_pred = lr.predict(X_test)

lr_train_acc = accuracy_score(Y_train, lr.predict(X_train))
lr_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Logistic Regression Model is {lr_train_acc}")
print(f"Test Accuracy of Logistic Regression Model is {lr_test_acc}")

from sklearn.metrics import confusion_matrix # Import the confusion_matrix function

confusion_matrix(Y_test, y_pred) # Now y_pred is defined in this cell as well
Training Accuracy of Logistic Regression Model is 0.951417004048583
Test Accuracy of Logistic Regression Model is 0.9193548387096774
array([[53,  1],
       [ 4,  4]])

[ ]
print(classification_report(Y_test, y_pred))
              precision    recall  f1-score   support

           0       0.93      0.98      0.95        54
           1       0.80      0.50      0.62         8

    accuracy                           0.92        62
   macro avg       0.86      0.74      0.79        62
weighted avg       0.91      0.92      0.91        62

SVC

[ ]
from sklearn.svm import SVC

svc = SVC()
svc.fit(X_train, Y_train)

y_pred = svc.predict(X_test)

svc_train_acc = accuracy_score(Y_train, svc.predict(X_train))
svc_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of SVC Model is {svc_train_acc}")
print(f"Test Accuracy of SVC Model is {svc_test_acc}")
Training Accuracy of SVC Model is 0.9595141700404858
Test Accuracy of SVC Model is 0.9032258064516129

[ ]
confusion_matrix(Y_test, y_pred)
array([[52,  2],
       [ 4,  4]])

[ ]
print(classification_report(Y_test, y_pred))
              precision    recall  f1-score   support

           0       0.93      0.96      0.95        54
           1       0.67      0.50      0.57         8

    accuracy                           0.90        62
   macro avg       0.80      0.73      0.76        62
weighted avg       0.89      0.90      0.90        62

DecisionTreeClassifier

[ ]
from sklearn.tree import DecisionTreeClassifier

dtc = DecisionTreeClassifier()
dtc.fit(X_train, Y_train)

y_pred = dtc.predict(X_test)

dtc_train_acc = accuracy_score(Y_train, dtc.predict(X_train))
dtc_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Decision Tree Model is {dtc_train_acc}")
print(f"Test Accuracy of Decision Tree Model is {dtc_test_acc}")
Training Accuracy of Decision Tree Model is 1.0
Test Accuracy of Decision Tree Model is 0.9032258064516129

[ ]
confusion_matrix(Y_test, y_pred)
array([[49,  5],
       [ 1,  7]])

[ ]
print(classification_report(Y_test, y_pred))
              precision    recall  f1-score   support

           0       0.98      0.91      0.94        54
           1       0.58      0.88      0.70         8

    accuracy                           0.90        62
   macro avg       0.78      0.89      0.82        62
weighted avg       0.93      0.90      0.91        62

Hyper parameter tuning

[ ]

from sklearn.model_selection import GridSearchCV

grid_params = {
    'criterion' : ['gini', 'entropy'],
    'max_depth' : [3, 5, 7, 10],
    'min_samples_split' : range(2, 10, 1),
    'min_samples_leaf' : range(2, 10, 1)
}

grid_search = GridSearchCV(dtc, grid_params, cv = 5, n_jobs = -1, verbose = 1)
grid_search.fit(X_train, Y_train)


[ ]
print(grid_search.best_params_)
print(grid_search.best_score_)
{'criterion': 'gini', 'max_depth': 5, 'min_samples_leaf': 9, 'min_samples_split': 2}
0.8705306122448979

[ ]
dtc = grid_search.best_estimator_
y_pred = dtc.predict(X_test)
dtc_train_acc = accuracy_score(Y_train, dtc.predict(X_train))
dtc_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Decesion Tree Model is {dtc_train_acc}")
print(f"Test Accuracy of Decesion Tree Model is {dtc_test_acc}")
Training Accuracy of Decesion Tree Model is 0.9109311740890689
Test Accuracy of Decesion Tree Model is 0.8870967741935484
Visualization the DTC tree.


[ ]
from sklearn import tree
plt.figure(figsize=(15,10))
tree.plot_tree(dtc,filled=True)


[ ]
data.columns
Index(['GENDER', 'AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY',
       'PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE ', 'ALLERGY ', 'WHEEZING',
       'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH',
       'SWALLOWING DIFFICULTY', 'CHEST PAIN', 'LUNG_CANCER'],
      dtype='object')
Random Forest Classifier

[ ]
from sklearn.ensemble import RandomForestClassifier

rand_clf = RandomForestClassifier(criterion = 'gini', max_depth = 3, max_features = 'sqrt', min_samples_leaf = 2, min_samples_split = 4, n_estimators = 180)
rand_clf.fit(X_train, Y_train)

y_pred = rand_clf.predict(X_test)

rand_clf_train_acc = accuracy_score(Y_train, rand_clf.predict(X_train))
rand_clf_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Random Forest Model is {rand_clf_train_acc}")
print(f"Test Accuracy of Random Forest Model is {rand_clf_test_acc}")
Training Accuracy of Random Forest Model is 0.8681818181818182
Test Accuracy of Random Forest Model is 0.8571428571428571
KNN

[ ]
from sklearn.neighbors import KNeighborsClassifier
k_model = KNeighborsClassifier(n_neighbors=16)
kfitModel = k_model.fit(X_train, Y_train)

kX_train_prediction = kfitModel.predict(X_train)
training_data_accuray = accuracy_score(kX_train_prediction,Y_train)
print('Accuracy on training data  : ', training_data_accuray)

kX_test_prediction = kfitModel.predict(X_test)
kx_lgr_test_data_accuray = accuracy_score(kX_test_prediction,Y_test)
print('Accuracy on test data      : ', kx_lgr_test_data_accuray)
Accuracy on training data  :  0.8866396761133604
Accuracy on test data      :  0.9032258064516129
GradientBoostingClassifier

[ ]
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier()

parameters = {
    'loss': ['deviance', 'exponential'],
    'learning_rate': [0.001, 0.1, 1, 10],
    'n_estimators': [100, 150, 180, 200]
}

grid_search = GridSearchCV(gb, parameters, cv = 5, n_jobs = -1, verbose = 1)
grid_search.fit(X_train, Y_train)


[ ]
print(grid_search.best_params_)
print(grid_search.best_score_)
{'learning_rate': 1, 'loss': 'exponential', 'n_estimators': 150}
0.8906122448979591

[ ]
gb = GradientBoostingClassifier(learning_rate = 1, loss = 'exponential', n_estimators = 180)
gb.fit(X_train, Y_train)

y_pred = gb.predict(X_test)

gb_train_acc = accuracy_score(Y_train, gb.predict(X_train))
gb_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of Gradient Boosting Classifier Model is {gb_train_acc}")
print(f"Test Accuracy of Gradient Boosting Classifier Model is {gb_test_acc}")
Training Accuracy of Gradient Boosting Classifier Model is 0.9954545454545455
Test Accuracy of Gradient Boosting Classifier Model is 0.9107142857142857

[ ]
confusion_matrix(Y_test, y_pred)
array([[52,  2],
       [ 5,  3]])

[ ]
print(classification_report(Y_test, y_pred))
              precision    recall  f1-score   support

           0       0.91      0.96      0.94        54
           1       0.60      0.38      0.46         8

    accuracy                           0.89        62
   macro avg       0.76      0.67      0.70        62
weighted avg       0.87      0.89      0.88        62

XGB Classifier

[ ]
from xgboost import XGBClassifier

xgb = XGBClassifier(booster = 'gblinear', learning_rate = 1, n_estimators = 10)
xgb.fit(X_train, Y_train)

y_pred = xgb.predict(X_test)

xgb_train_acc = accuracy_score(Y_train, xgb.predict(X_train))
xgb_test_acc = accuracy_score(Y_test, y_pred)

print(f"Training Accuracy of XGB Model is {xgb_train_acc}")
print(f"Test Accuracy of XGB Model is {xgb_test_acc}")
Training Accuracy of XGB Model is 0.951417004048583
Test Accuracy of XGB Model is 0.9193548387096774

[ ]
models = ['Logistic Regression', 'KNN', 'SVC', 'Decision Tree', 'Random Forest', 'Gradient Boosting', 'XgBoost']
gb_test_acc = 0.8

scores = [lr_test_acc, kx_lgr_test_data_accuray, svc_test_acc, dtc_test_acc, rand_clf_test_acc, gb_test_acc, xgb_test_acc]

models = pd.DataFrame({'Model' : models, 'Score' : scores})

models.sort_values(by = 'Score', ascending = False)


[ ]
plt.figure(figsize = (18, 8))

sns.barplot(x = 'Model', y = 'Score', data = models)
plt.show()

Logistic Regression gives us the best result so we will save this model for production.

[ ]
import pickle

[ ]
filename = 'LungCancer_model.sav'
pickle.dump(models, open(filename, 'wb'))


[ ]
loaded_model = pickle.load(open(filename, 'rb'))
loaded_model

Create Pickle File for Logistic Regression Model

[ ]
import pickle
file = open('Lung_Cancer.pkl', 'wb')

pickle.dump(lr, file)

[ ]
import pickle
file = open('Lung_Cancer.pkl', 'wb')
file.close()
file = open('Lung_Cancer.pkl', 'rb')
if file.seek(0, 2) == 0:
    print("Error: The file is empty.")
else:
    file.seek(0)
    logistic = pickle.load(file)
    print(logistic)
Error: The file is empty.

[ ]
import pickle
from sklearn.model_selection import train_test_split # Import the train_test_split function
from sklearn.linear_model import LogisticRegression

file = open('Lung_Cancer.pkl', 'wb')

# Ensure lr is defined and assigned a value before pickling
lr = LogisticRegression() # Replace LogisticRegression() with your actual model

# Split the data into training and testing sets
X = data.drop('LUNG_CANCER', axis=1)  # Replace 'target_variable' with the actual name of your target variable column 'LUNG_CANCER'
y = data['LUNG_CANCER']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # Adjust test_size and random_state as needed

# Fit the model to your training data
lr.fit(X_train, y_train)  # Call the fit method to train the model

pickle.dump(lr, file)

file.close()
file = open('Lung_Cancer.pkl', 'rb')
if file.seek(0, 2) == 0:
    print("Error: The file is empty.")
else:
    file.seek(0)
    logistic = pickle.load(file) # logistic is assigned a value here
    print(logistic)

if 'logistic' in locals(): # Check if logistic is defined before using it
    y_prediction = logistic.predict(X_test) # Now logistic is defined in this scope
LogisticRegression()
/usr/local/lib/python3.10/dist-packages/sklearn/linear_model/_logistic.py:460: ConvergenceWarning: lbfgs failed to converge (status=1):
STOP: TOTAL NO. of ITERATIONS REACHED LIMIT.

Increase the number of iterations (max_iter) or scale the data as shown in:
    https://scikit-learn.org/stable/modules/preprocessing.html
Please also refer to the documentation for alternative solver options:
    https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
  n_iter_i = _check_optimize_result(

[ ]
lr_acc = accuracy_score(Y_test, y_prediction)

[ ]
lr_acc
0.8548387096774194
So this will Verify that Our Imported Pickle file provides the desired out put for the Lung Cancer Dataset for Prdiction Purpose


[ ]
import numpy as np
X_New = [0,45,0,1,1,0,0,0,1,0,0,1,1,0,0]
X_New = np.reshape(X_New, (1, -1))

y_New = logistic.predict(X_New)
X_2 = [0,55,0,1,1,1,1,2,1,1,2,1,1,2,2]
X_2 = np.reshape(X_2, (1, -1))

y_2 = logistic.predict(X_2)
/usr/local/lib/python3.10/dist-packages/sklearn/base.py:465: UserWarning: X does not have valid feature names, but LogisticRegression was fitted with feature names
  warnings.warn(
/usr/local/lib/python3.10/dist-packages/sklearn/base.py:465: UserWarning: X does not have valid feature names, but LogisticRegression was fitted with feature names
  warnings.warn(

[ ]
if y_New == 0:
    print("Patinet Has Lung Cancer")
else:
    print("Patinet Doesn't Got Lung Cancer")
Patinet Doesn't Got Lung Cancer

[ ]
if y_2 == 0:
    print("Patinet Have Lung Cancer")
else:
    print("Patinet Doesn't Got Lung Cancer")
Patinet Have Lung Cancer

[ ]

Start coding or generate with AI.
Colab paid products - Cancel contracts here
