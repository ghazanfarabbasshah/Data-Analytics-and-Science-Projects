import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("winequality-red.csv", sep=";")

# Convert quality scores into binary categories
df["quality_category"] = df["quality"].apply(
    lambda x: 1 if x >= 7 else 0
)

# Display category counts
print("\nQuality Category Distribution:")
print(df["quality_category"].value_counts())

# Display percentages
print("\nPercentage Distribution:")
print(
    df["quality_category"]
    .value_counts(normalize=True)
    .mul(100)
)

# Input features: 11 chemical properties
X = df.drop(["quality", "quality_category"], axis=1)

# Target: binary quality category
y = df["quality_category"]

# Check shapes
print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

# Train and Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


#------------------------------------ Train the Random Forest Model--------------------------
from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

print("Random Forest model trained successfully!")

# ------------------------------Predict wine categories using test data----------------------------
y_pred_rf = rf_model.predict(X_test)

print("Actual values:")
print(y_test.head(30).tolist())

print("\nPredicted values:")
print(y_pred_rf[:30])



# Measuring Accuracy, Classification Report, Confusion  Matrix
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Accuracy
accuracy = accuracy_score(y_test, y_pred_rf)
print("Random Forest Accuracy:", accuracy)

# 2. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# 3. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))


# -------------------------------Train and Test SGD Model------------------------------------
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier

# Scale the features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create SGD model
sgd_model = SGDClassifier(
    random_state=42,
    max_iter=1000,
    tol=1e-3
) 
print("\n\n\n")

# Train the model
sgd_model.fit(X_train_scaled, y_train)

print("SGD Classifier trained successfully!")

# Make predictions
y_pred_sgd = sgd_model.predict(X_test_scaled)

print("\nActual values:")
print(y_test.head(30).tolist())

print("\nPredicted values:")
print(y_pred_sgd[:30])

# Confusion Matrix for this Model
# 1. Accuracy
accuracy_sgd = accuracy_score(y_test, y_pred_sgd)
print("SGD Accuracy:", accuracy_sgd)

# 2. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_sgd))

# 3. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_sgd))


# ------------------Third Model: Support Vector Classifier-------------------------
from sklearn.svm import SVC

# Create SVC model
svc_model = SVC(kernel="rbf")

# Train the model
svc_model.fit(X_train_scaled, y_train)

print("SVC model trained successfully!")

# Make predictions
y_pred_svc = svc_model.predict(X_test_scaled)

print("\nActual values:")
print(y_test.head(30).tolist())

print("\nPredicted values:")
print(y_pred_svc[:30]) 

# Accuracy and Confusion Matrix
# 1. Accuracy
accuracy_svc = accuracy_score(y_test, y_pred_svc)
print("SVC Accuracy:", accuracy_svc)

# 2. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_svc))

# 3. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_svc))


# Feauture Importance for Random Forest
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Print results in terminal
print("\nRandom Forest Feature Importance:\n")
print(feature_importance.to_string(index=False))