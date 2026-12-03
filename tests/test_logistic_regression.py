import pandas as pd

from sklearn.model_selection import train_test_split


# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")


# Select features
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

TARGET = "Machine failure"

X = df[FEATURES]
y = df[TARGET]


# Original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Training/validation split
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)


# Display results
print("--- DATASET SPLIT RESULTS ---")

print("Training subset:", X_train_sub.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\n--- FAILURE DISTRIBUTION ---")

print("Training failure rate:", y_train_sub.mean())
print("Validation failure rate:", y_val.mean())
print("Testing failure rate:", y_test.mean())