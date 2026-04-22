import pandas as pd

df = pd.read_csv("data.csv")

print("----- DATA INFO -----")
print(df.info())

print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

df = pd.get_dummies(df, drop_first=True)

print("\n----- CLEANED DATA -----")
print(df.head())

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x='churn', data=df)
plt.title("Customer Churn Count")
plt.show()

# 2. Age vs Churn
sns.boxplot(x='churn', y='age', data=df)
plt.title("Age vs Churn")
plt.show()

# 3. Balance vs Churn
sns.boxplot(x='churn', y='balance', data=df)
plt.title("Balance vs Churn")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Features and target
X = df.drop('churn', axis=1)
y = df['churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("\n----- MODEL ACCURACY -----")
print(accuracy_score(y_test, y_pred))

print("\n----- CONFUSION MATRIX -----")
print(confusion_matrix(y_test, y_pred))