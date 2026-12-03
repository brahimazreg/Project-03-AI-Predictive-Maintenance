import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Select sensor columns
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Create distribution plots
plt.figure(figsize=(14, 10))

for i, column in enumerate(sensor_columns, 1):
    plt.subplot(3, 2, i)
    sns.histplot(data=df, x=column, kde=True)
    plt.title(f"Distribution of {column}")

plt.tight_layout()
plt.show()

# ------------------------


# Boxplots for all sensor variables

plt.figure(figsize=(14, 10))

for i, column in enumerate(sensor_columns, 1):
    plt.subplot(3, 2, i)

    sns.boxplot(x=df[column])

    plt.title(f"Outlier Detection - {column}")

plt.tight_layout()
plt.show()

# Compare rotational speed for normal and failed machines
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Rotational speed [rpm]"
)

plt.title("Rotational Speed vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Rotational Speed (rpm)")

plt.show()

# Compare torque for normal and failed machines
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Torque [Nm]"
)

plt.title("Torque vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Torque (Nm)")

plt.show()

# Compare tool wear for normal and failed machines
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Tool wear [min]"
)

plt.title("Tool Wear vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Tool Wear (minutes)")

plt.show()

# Compare air temperature with machine failure
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Air temperature [K]"
)

plt.title("Air Temperature vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Air Temperature (K)")

plt.show()

# Compare process temperature with machine failure
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Process temperature [K]"
)

plt.title("Process Temperature vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Process Temperature (K)")

plt.show()

# Correlation analysis
correlation_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

correlation_matrix = df[correlation_columns].corr()

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Sensor Variables Correlation Heatmap")

plt.tight_layout()
plt.show()

# Analyze machine type distribution
print("\n--- MACHINE TYPE DISTRIBUTION ---")
print(df["Type"].value_counts())

print("\n--- MACHINE TYPE PERCENTAGES ---")
print(df["Type"].value_counts(normalize=True) * 100)

# Visualize machine type distribution
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Type")

plt.title("Distribution of Machine Types")
plt.xlabel("Machine Type")
plt.ylabel("Number of Machines")

plt.show()

# Analyze machine failure rates by machine type

print("\n--- FAILURE COUNTS BY MACHINE TYPE ---")

failure_counts = pd.crosstab(
    df["Type"],
    df["Machine failure"]
)

print(failure_counts)


print("\n--- FAILURE RATES BY MACHINE TYPE (%) ---")

failure_rates = pd.crosstab(
    df["Type"],
    df["Machine failure"],
    normalize="index"
) * 100

print(failure_rates)

# Count occurrences of each failure mode
failure_modes = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

failure_counts = df[failure_modes].sum()

print(failure_counts)

# Calculate failure mode percentages

failure_percentages = (failure_counts / len(df)) * 100

print("\n--- FAILURE MODE PERCENTAGES ---")
print(failure_percentages.round(2))

# Count the number of failure modes per record

failure_mode_combinations = df[failure_modes].sum(axis=1)

print("\n--- FAILURE MODE COMBINATIONS ---")
print(failure_mode_combinations.value_counts().sort_index())

# Compare failure modes with machine failure

failure_comparison = pd.crosstab(
    df["Machine failure"],
    failure_mode_combinations > 0
)

print("\n--- MACHINE FAILURE VS FAILURE MODE FLAGS ---")
print(failure_comparison)

# Visualize failure mode occurrences

plt.figure(figsize=(10, 5))

sns.barplot(
    x=failure_counts.index,
    y=failure_counts.values
)

plt.title("Failure Mode Occurrences")
plt.xlabel("Failure Mode")
plt.ylabel("Number of Occurrences")

plt.show()

# Feature selection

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

print("\n--- FEATURE DATASET ---")
print(X.head())

print("\n--- TARGET DATASET ---")
print(y.head())

# Check dataset dimensions and data types

print("\n--- DATASET SHAPES ---")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\n--- FEATURE DATA TYPES ---")
print(X.dtypes)

# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- TRAINING AND TESTING DATA ---")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\n--- FAILURE DISTRIBUTION ---")

print("Training set:")
print(y_train.value_counts())
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting set:")
print(y_test.value_counts())
print(y_test.value_counts(normalize=True) * 100)