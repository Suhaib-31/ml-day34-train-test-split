import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

print("===== Train-Test Split =====\n")

# Load Dataset
df = pd.read_csv("student_data.csv")

print("Dataset:\n")
print(df)

# Features
X = df[["StudyHours", "Attendance"]]

# Target
y = df["Marks"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# Train Model
model = LinearRegression()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

print("\nActual Values:")
print(list(y_test))

print("\nPredicted Values:")
print(predictions)

# Evaluation
mae = mean_absolute_error(
    y_test,
    predictions
)

print("\nMean Absolute Error:", round(mae, 2))