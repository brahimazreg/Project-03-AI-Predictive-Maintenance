
import pandas as pd

from sklearn.model_selection import train_test_split

from src.features.build_features import preprocess_data


# 1. Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")



# 2. Select features and target
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

X = df[features]
y = df["Machine failure"]


# 3. Recreate training/testing split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Apply preprocessing
X_train_processed, X_test_processed, fitted_preprocessor = (
    preprocess_data(X_train, X_test)
)


# 5. Display results
print("\n--- PREPROCESSING RESULTS ---")

print("Original training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\n--- TARGET SHAPES ---")
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\n--- PREPROCESSING COMPLETED ---")


# 6. Verify numerical standardization

print("\n--- NUMERICAL STANDARDIZATION CHECK ---")

print("Feature means:")
print(X_train_processed[:, :5].mean(axis=0))

print("\nFeature standard deviations:")
print(X_train_processed[:, :5].std(axis=0))

# 7. Verify categorical encoding

print("\n--- CATEGORICAL ENCODING CHECK ---")

print("Encoded categories:")
print(
    fitted_preprocessor
    .named_transformers_["cat"]
    .categories_
)

print("\nFirst 10 encoded categorical records:")
print(X_train_processed[:10, 5:])
