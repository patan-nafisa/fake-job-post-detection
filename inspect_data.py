import pandas as pd

df = pd.read_csv("data/fake_job_postings.csv")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())
print("\nReal vs Fake jobs:")
print(df["fraudulent"].value_counts())