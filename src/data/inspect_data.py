import pandas as pd

# Load the raw dataset
file_path = "data/raw/ai4i2020.csv"
df = pd.read_csv(file_path)

# Display basic information
print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- MACHINE FAILURE DISTRIBUTION ---")
print(df["Machine failure"].value_counts())

print("\n--- FAILURE PERCENTAGES ---")
print(df["Machine failure"].value_counts(normalize=True) * 100)

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

#-----------------
print("\n--- SENSOR DATA STATISTICS ---")

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print(df[sensor_columns].describe())