# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("studentsPerformance.csv")

print("First 5 rows:")
print(df.head())

# Basic Info
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Rename Columns
df.columns = df.columns.str.replace(" ", "_")

# Visualization 1
sns.boxplot(x='gender', y='math_score', data=df)
plt.title("Gender vs Math Score")
plt.show()

# Visualization 2
sns.barplot(x='test_preparation_course', y='math_score', data=df)
plt.title("Test Preparation Impact")
plt.show()

# Visualization 3
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# Convert Categorical Data
df = pd.get_dummies(df, drop_first=True)

# Features & Target
X = df.drop("math_score", axis=1)
y = df["math_score"]

# Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
from sklearn.metrics import mean_absolute_error, r2_score

print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))