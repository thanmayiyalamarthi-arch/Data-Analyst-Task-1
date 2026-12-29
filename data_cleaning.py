import matplotlib.pyplot as plt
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
# =====================================
# OUTLIER DETECTION USING IQR METHOD
# =====================================

print("\nOUTLIER DETECTION")

columns_to_check = [
    "age",
    "annual_income_k",
    "spending_score_1100"
]

for col in columns_to_check:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]
    print(f"\nColumn: {col}")
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Number of Outliers:", len(outliers))
# =====================================
# EXPLORATORY DATA ANALYSIS (EDA)
# =====================================

import os

os.makedirs("visualizations", exist_ok=True)

# GRAPH 1: Gender Distribution

gender_counts = df["gender"].value_counts()

plt.figure(figsize=(7, 5))
gender_counts.plot(kind="bar")
plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/gender_distribution.png")
plt.close()


# GRAPH 2: Age Distribution

plt.figure(figsize=(7, 5))
plt.hist(df["age"], bins=15, edgecolor="black")
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("visualizations/age_distribution.png")
plt.close()


# GRAPH 3: Annual Income vs Spending Score

plt.figure(figsize=(7, 5))
plt.scatter(
    df["annual_income_k"],
    df["spending_score_1100"],
    alpha=0.7
)
plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.tight_layout()
plt.savefig("visualizations/income_vs_spending.png")
plt.close()

print("\nThree visualizations saved successfully!")
# =====================================
# CUSTOMER ANALYSIS AND INSIGHTS
# =====================================

print("\nCUSTOMER ANALYSIS")

print("\nAverage Customer Age:")
print(round(df["age"].mean(), 2))

print("\nAverage Annual Income:")
print(round(df["annual_income_k"].mean(), 2))

print("\nAverage Spending Score:")
print(round(df["spending_score_1100"].mean(), 2))

print("\nCustomer Count by Gender:")
print(df["gender"].value_counts())

print("\nAverage Spending Score by Gender:")
print(df.groupby("gender")["spending_score_1100"].mean().round(2))

print("\nAverage Income by Gender:")
print(df.groupby("gender")["annual_income_k"].mean().round(2))

print("\nEDA Completed Successfully!")
print("\nData Cleaning Completed Successfully!")
print("Final Dataset Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
print("Remaining Duplicates:", df.duplicated().sum())