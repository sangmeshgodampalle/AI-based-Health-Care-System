"""
Improved Lung Cancer Prediction using XGBoost Classifier
--------------------------------------------------------
This script enhances model performance using XGBoost, feature importance analysis,
and model evaluation (accuracy and confusion matrix).
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv('Lung_Cancer_Dataset.csv')
df.columns = df.columns.str.strip()

# Drop missing values
df.dropna(inplace=True)

# Target column
target_column = 'LUNG_CANCER'
if target_column not in df.columns:
    raise ValueError("Target column 'LUNG_CANCER' not found.")

# One-hot encoding (if needed)
if df.select_dtypes(include='object').shape[1] > 0:
    df = pd.get_dummies(df, drop_first=True)

# Features and labels
X = df.drop(columns=[target_column])
y = df[target_column]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost Classifier
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save model and feature columns
joblib.dump(model, 'lung_cancer_xgb_model.pkl')
joblib.dump(X_train.columns.tolist(), 'lung_features.pkl')

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Plot accuracy
plt.figure(figsize=(5, 4))
plt.bar(['Accuracy'], [accuracy], color='green')
plt.ylim(0, 1)
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.show()

# Plot feature importance
plt.figure(figsize=(10, 6))
xgb_importance = model.feature_importances_
features = X.columns
sns.barplot(x=xgb_importance, y=features)
plt.title('Feature Importance')
plt.show()
