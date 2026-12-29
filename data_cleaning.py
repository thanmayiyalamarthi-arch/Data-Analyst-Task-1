import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/Mall_Customers.csv")

# Display first five rows
print(df.head())

# Display dataset information
print(df.info())

# Display dataset shape
print(df.shape)
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check unique gender values
print("\nGender Values:")
print(df["Gender"].unique())

# Check column names
print("\nColumn Names:")
print(df.columns)

# Check data types
print("\nData Types:")
print(df.dtypes)
# DATA CLEANING

# 1. Remove duplicate records
df = df.drop_duplicates()

# 2. Handle missing values
for col in df.select_dtypes(include="number").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna("Unknown")

# 3. Standardize Gender
df["Gender"] = df["Gender"].str.strip().str.title()

# 4. Standardize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace(r"[^a-z0-9_]", "", regex=True)
)

# 5. Save cleaned dataset
df.to_csv(
    "cleaned_dataset/cleaned_mall_customers.csv",
    index=False
)

print("\nData Cleaning Completed Successfully!")
print("Final Dataset Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
print("Remaining Duplicates:", df.duplicated().sum())