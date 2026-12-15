import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("Housing.csv")

# Drop X Price Column
X = df.drop("price", axis=1)
y = df["price"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Priniting Categorial Columns Using Feature X
categorical_columns = X.select_dtypes(include="object").columns
print(categorical_columns)

# Binary Mapping
# Mapping Yes and No (6) columns into 1 and 0
binary_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for col in binary_columns:
    X[col] = X[col].map({"yes": 1, "no": 0})

print(X[binary_columns].head())

# One Hot Coding for Furnished_Status by using pd.get_dummies
X = pd.get_dummies(X, columns=["furnishingstatus"], drop_first=True, dtype=int)

# Two columns for Unfurnished and semiFurnished are added
print(X.head())
print("\nData types:")
print(X.dtypes)
print("\nShape:", X.shape)

# Verify all columns are numerical
print(X.dtypes)
print("\nRemaining categorical columns:")
print(X.select_dtypes(include="object").columns)


# Dividing into 80/20 80% for Training and 20% for Testing 
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Actually Train the model on Training dataset
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# Prectict the price on Test Dataset
y_pred = model.predict(X_test)

# Comparision of Actual Price with Predicted Price
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))

# Evaluation of Model 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mse)

print("RMSE:", rmse)
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


residuals = y_test - y_pred

print("Mean Error:", residuals.mean())
print("Minimum Error:", residuals.min())
print("Maximum Error:", residuals.max())

