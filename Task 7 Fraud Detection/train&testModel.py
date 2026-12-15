# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("creditcard.csv")

# Log transformation helps visualize highly skewed amounts
df["Log_Amount"] = np.log1p(df["Amount"])

# Convert elapsed seconds into an approximate hour of the day
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)

# Calculate fraudulent transactions per hour
fraud_by_hour = df[df["Class"] == 1].groupby("Hour").size()

# Separate input features and target variable

# Remove EDA-only columns; retain original Time and Amount
X = df.drop(columns=["Class", "Log_Amount", "Hour"])
y = df["Class"]

# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset shapes
print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

# Check class distribution in training data
print("\nTraining Class Distribution:")
print(y_train.value_counts())

# Check class distribution in testing data
print("\nTesting Class Distribution:")
print(y_test.value_counts())


# Import required libraries
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Standardize features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

# Check class distribution after SMOTE
print("Class Distribution Before SMOTE:")
print(y_train.value_counts())

print("\nClass Distribution After SMOTE:")
print(y_train_smote.value_counts())

print("\nTraining Shape After SMOTE:")
print(X_train_smote.shape)

# ------------------------Logistic Regression Model-----------------------

# Import Logistic Regression
from sklearn.linear_model import LogisticRegression

# Initialize the model
lr_model = LogisticRegression(max_iter=1000)

# Train the model using SMOTE-balanced data
lr_model.fit(X_train_smote, y_train_smote)

# Make predictions on original testing data
y_pred_lr = lr_model.predict(X_test_scaled)

# Predict fraud probabilities for ROC-AUC evaluation
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression Model Training Completed!")

# ------------------------For accuracy and Confusion Matrix--------------------
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)


# Evaluate Logistic Regression

print("\nLogistic Regression Evaluation")
print("--------------------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred_lr) * 100, 2), "%")

print("Precision:", round(precision_score(y_test, y_pred_lr), 4))
print("Recall:", round(recall_score(y_test, y_pred_lr), 4))
print("F1-Score:", round(f1_score(y_test, y_pred_lr), 4))

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))

# ROC-AUC score
auc_lr = roc_auc_score(y_test, y_prob_lr)

print("\nROC-AUC Score:", round(auc_lr, 4))

# Plot ROC curve
# fpr, tpr, thresholds = roc_curve(y_test, y_prob_lr)

# plt.figure(figsize=(7, 5))
# plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc_lr:.4f})")
# plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

# plt.title("ROC Curve - Logistic Regression")
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.legend()
# plt.tight_layout()
# plt.show()


# ------------------------Random Forest Model----------------------------------
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_smote, y_train_smote)

y_pred_rf = rf_model.predict(X_test_scaled)
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]

print("Random Forest Model Training Completed!")


print("\nRandom Forest Evaluation")
print("--------------------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred_rf) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, y_pred_rf), 4))
print("Recall:", round(recall_score(y_test, y_pred_rf), 4))
print("F1-Score:", round(f1_score(y_test, y_pred_rf), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

auc_rf = roc_auc_score(y_test, y_prob_rf)
print("\nROC-AUC Score:", round(auc_rf, 4))

fpr, tpr, thresholds = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc_rf:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.title("ROC Curve - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()


# Get feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

# Sort by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))


# Graph for Feautures
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()
